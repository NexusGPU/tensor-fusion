package kubernetes

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/NexusGPU/tensor-fusion/pkg/hypervisor/api"
	"github.com/NexusGPU/tensor-fusion/pkg/hypervisor/framework"
	"github.com/NexusGPU/tensor-fusion/pkg/hypervisor/worker"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	pluginapi "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
	"k8s.io/kubernetes/pkg/kubelet/cm/devicemanager/checkpoint"
)

const (
	testGPU5Key  = "gpu-e18cd69d-5672-8b34-f838-b4636b2e877d"
	testGPU5UUID = "GPU-e18cd69d-5672-8b34-f838-b4636b2e877d"
	testGPU6Key  = "gpu-ec3e15d7-a694-a15b-81c1-adc0bdb81334"
	testGPU6UUID = "GPU-ec3e15d7-a694-a15b-81c1-adc0bdb81334"
)

func newIndexConflictPod(name, uid, resourceName, indexAnnotation, gpuID string) *corev1.Pod {
	annotations := map[string]string{
		constants.TFLOPSRequestAnnotation: "989",
		constants.VRAMRequestAnnotation:   "81559Mi",
		constants.TFLOPSLimitAnnotation:   "989",
		constants.VRAMLimitAnnotation:     "81559Mi",
		constants.IsolationModeAnnotation: string(tfv1.IsolationModeShared),
		constants.QoSLevelAnnotation:      "high",
		constants.GpuPoolKey:              "default",
		constants.GPUDeviceIDsAnnotation:  gpuID,
	}
	if indexAnnotation != "" {
		annotations[constants.PodIndexAnnotation] = indexAnnotation
	}
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: "llm-inference",
			UID:       types.UID(uid),
			Labels: map[string]string{
				constants.TensorFusionEnabledLabelKey: constants.TrueStringValue,
				constants.LabelComponent:              constants.ComponentWorker,
				constants.WorkloadKey:                 name,
			},
			Annotations: annotations,
		},
		Spec: corev1.PodSpec{
			NodeName: "slc-p01-r201-svr02",
			Containers: []corev1.Container{{
				Name: "vllm-worker",
				Resources: corev1.ResourceRequirements{
					Limits: corev1.ResourceList{
						corev1.ResourceName(resourceName): resource.MustParse("1"),
					},
				},
			}},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodPending,
		},
	}
}

func newIndexConflictFixture(t *testing.T) (*KubeletBackend, []*DevicePlugin, *worker.AllocationController) {
	t.Helper()
	devices := map[string]*api.DeviceInfo{
		testGPU5Key: {
			UUID:       testGPU5Key,
			Vendor:     constants.AcceleratorVendorNvidia,
			Index:      5,
			DeviceNode: map[string]string{"/dev/nvidia5": "/dev/nvidia5"},
		},
		testGPU6Key: {
			UUID:       testGPU6Key,
			Vendor:     constants.AcceleratorVendorNvidia,
			Index:      6,
			DeviceNode: map[string]string{"/dev/nvidia6": "/dev/nvidia6"},
		},
	}
	devCtrl := &stubDeviceController{devices: devices}
	allocCtrl := worker.NewAllocationController(devCtrl)

	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)

	cache := &PodCacheManager{
		ctx:               ctx,
		nodeName:          "slc-p01-r201-svr02",
		cachedPod:         map[string]*corev1.Pod{},
		indexToWorkerInfo: map[int]*api.WorkerInfo{},
		stopCh:            make(chan struct{}),
		workerChangedCh:   make(chan struct{}, 1),
		indexSubscribers:  map[int]map[*workerInfoSubscriber]struct{}{},
		changeSubscribers: map[int]map[*indexChangeSubscriber]struct{}{},
		podSubscribers:    map[string]chan<- *api.WorkerInfo{},
	}
	go cache.runWorkerChangeEventBus()

	b := &KubeletBackend{
		ctx:                  ctx,
		nodeName:             "slc-p01-r201-svr02",
		deviceController:     devCtrl,
		allocationController: allocCtrl,
		podCacher:            cache,
		workers:              map[string]*api.WorkerInfo{},
		subscribers:          map[string]struct{}{},
	}
	require.NoError(t, b.RegisterWorkerUpdateHandler(framework.WorkerChangeHandler{
		OnPrepare: func(string) error { return nil },
	}))

	plugins := NewDevicePlugins(ctx, devCtrl, b.allocateWorkerDevices, cache)
	return b, plugins, allocCtrl
}

// Reproduces the exact production incident:
// Pod A (GPU 5) is already allocated and still Pending (pulling image), holding
// index_0=1. Pod B (watermark, GPU 6) is bound without tensor-fusion.ai/index
// annotation. Kubelet calls Allocate for Pod B; hypervisor must NOT return
// Pod A's GPU 5 to Pod B.
func TestDevicePluginAllocate_DoesNotCrossAllocatePendingPodGPU(t *testing.T) {
	b, plugins, allocCtrl := newIndexConflictFixture(t)
	dp := plugins[1] // tensor-fusion.ai/index_0
	resName := constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0"

	podA := newIndexConflictPod("pod-a", "uid-pod-a", resName, "1", testGPU5Key)
	b.podCacher.onPodAdd(podA)

	// Step 1: Kubelet allocates Pod A -> must get GPU 5.
	respA, err := dp.Allocate(t.Context(), &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-1"}}},
	})
	require.NoError(t, err)
	require.Len(t, respA.ContainerResponses, 1)
	assert.Equal(t, testGPU5UUID, respA.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv])

	// Step 2: Pod A remains Pending (e.g., pulling vLLM image).
	// Pod B (watermark) arrives on the same node with index_0=1, gpu-6, and EMPTY index annotation.
	podB := newIndexConflictPod("watermark", "uid-watermark", resName, "", testGPU6Key)
	b.podCacher.onPodAdd(podB)

	// Step 3: Kubelet calls Allocate for Pod B with a disjoint dummy device ID.
	respB, err := dp.Allocate(t.Context(), &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-2"}}},
	})
	require.NoError(t, err)
	require.Len(t, respB.ContainerResponses, 1)
	assert.Equal(t, testGPU6UUID, respB.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv],
		"Pod B must receive its own GPU 6, never Pod A's GPU 5")

	_, exists := allocCtrl.GetWorkerAllocation(string(podB.UID))
	assert.True(t, exists, "Pod B's own UID must be recorded in allocation controller")
}

// Reproduces hypervisor restart between Pod A's Allocate and Pod B's Allocate:
// in-memory servedDevices is empty, but kubelet's pod-resources API still shows
// Pod A holding "0-1". Pod B must still get GPU 6, never GPU 5.
func TestDevicePluginAllocate_UsesKubeletPodResourcesAcrossRestart(t *testing.T) {
	b, plugins, _ := newIndexConflictFixture(t)
	dp := plugins[1]
	resName := constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0"

	podA := newIndexConflictPod("pod-a", "uid-pod-a", resName, "1", testGPU5Key)
	podB := newIndexConflictPod("watermark", "uid-watermark", resName, "", testGPU6Key)
	b.podCacher.onPodAdd(podA)
	b.podCacher.onPodAdd(podB)

	// Simulate fresh hypervisor after restart (dp.servedDevices is empty),
	// while kubelet pod-resources reports Pod A already has "0-1".
	dp.allocatedPodDevices = func(context.Context) (map[types.NamespacedName]map[string][]string, error) {
		return map[types.NamespacedName]map[string][]string{
			{Namespace: podA.Namespace, Name: podA.Name}: {"vllm-worker": {"0-1"}},
		}, nil
	}

	respB, err := dp.Allocate(t.Context(), &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-2"}}},
	})
	require.NoError(t, err)
	assert.Equal(t, testGPU6UUID, respB.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv])
}

// Reproduces the informer-lag variant: Pod A is already allocated and still
// Pending, and kubelet calls Allocate for Pod B BEFORE Pod B enters PodCacheManager.
// Allocate must wait for Pod B instead of returning Pod A's GPU.
func TestDevicePluginAllocate_WaitsDuringInformerLagInsteadOfReusingPodA(t *testing.T) {
	b, plugins, _ := newIndexConflictFixture(t)
	dp := plugins[1]
	resName := constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0"

	podA := newIndexConflictPod("pod-a", "uid-pod-a", resName, "1", testGPU5Key)
	b.podCacher.onPodAdd(podA)

	respA, err := dp.Allocate(t.Context(), &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-1"}}},
	})
	require.NoError(t, err)
	assert.Equal(t, testGPU5UUID, respA.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv])

	// Pod B has NOT entered informer cache yet when kubelet calls Allocate for Pod B.
	resultCh := make(chan *pluginapi.AllocateResponse, 1)
	errCh := make(chan error, 1)
	go func() {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		resp, err := dp.Allocate(ctx, &pluginapi.AllocateRequest{
			ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-2"}}},
		})
		if err != nil {
			errCh <- err
			return
		}
		resultCh <- resp
	}()

	// Must NOT return Pod A's GPU immediately while Pod B is not yet in cache.
	select {
	case resp := <-resultCh:
		t.Fatalf("Allocate returned prematurely before Pod B arrived in cache: %+v", resp.ContainerResponses[0].Envs)
	case err := <-errCh:
		t.Fatalf("Allocate failed prematurely: %v", err)
	case <-time.After(150 * time.Millisecond):
	}

	// Now Pod B arrives in informer cache -> Allocate must unblock with Pod B's GPU 6.
	podB := newIndexConflictPod("watermark", "uid-watermark", resName, "1", testGPU6Key)
	b.podCacher.onPodAdd(podB)

	select {
	case resp := <-resultCh:
		require.Len(t, resp.ContainerResponses, 1)
		assert.Equal(t, testGPU6UUID, resp.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv])
	case err := <-errCh:
		t.Fatalf("Allocate failed after Pod B arrived: %v", err)
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for Pod B allocation")
	}
}

// Verifies that two simultaneously unallocated Pods claiming the same index on
// the same resource refuse to guess until one leaves.
func TestDevicePluginAllocate_RefusesAmbiguousSimultaneousUnallocatedPods(t *testing.T) {
	b, plugins, _ := newIndexConflictFixture(t)
	dp := plugins[1]
	resName := constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0"

	podA := newIndexConflictPod("pod-a", "uid-pod-a", resName, "1", testGPU5Key)
	podB := newIndexConflictPod("pod-b", "uid-pod-b", resName, "", testGPU6Key)
	b.podCacher.onPodAdd(podA)
	b.podCacher.onPodAdd(podB)

	ctx, cancel := context.WithTimeout(t.Context(), 200*time.Millisecond)
	defer cancel()
	_, err := dp.Allocate(ctx, &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-1"}}},
	})
	require.Error(t, err, "must not guess when multiple unallocated pods claim the same index")
}

// Verifies v1 legacy tensor-fusion.ai/index=1 and v2 tensor-fusion.ai/index_0=1
// stay isolated and never trigger false ambiguity against each other.
func TestDevicePluginAllocate_IsolatesLegacyV1AndV2IndexResources(t *testing.T) {
	b, plugins, _ := newIndexConflictFixture(t)
	legacyDP := plugins[0] // tensor-fusion.ai/index
	v2DP := plugins[1]     // tensor-fusion.ai/index_0

	legacyPod := newIndexConflictPod("v1-pod", "uid-v1", constants.PodIndexAnnotation, "1", testGPU5Key)
	v2Res := constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0"
	v2Pod := newIndexConflictPod("v2-pod", "uid-v2", v2Res, "1", testGPU6Key)
	b.podCacher.onPodAdd(legacyPod)
	b.podCacher.onPodAdd(v2Pod)

	respV1, err := legacyDP.Allocate(t.Context(), &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0"}}},
	})
	require.NoError(t, err)
	assert.Equal(t, testGPU5UUID, respV1.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv])

	respV2, err := v2DP.Allocate(t.Context(), &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-1"}}},
	})
	require.NoError(t, err)
	assert.Equal(t, testGPU6UUID, respV2.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv])
}

// Reproduces the checkpoint mismatch recovery defect: kubelet's checkpoint holds
// GPU 5 under watermark's UID while watermark's annotation says GPU 6.
func TestWorkerRecoveryDetectsCheckpointDeviceMismatch(t *testing.T) {
	devices := map[string]*api.DeviceInfo{
		testGPU5Key: {
			UUID:       testGPU5Key,
			Vendor:     constants.AcceleratorVendorNvidia,
			Index:      5,
			DeviceNode: map[string]string{"/dev/nvidia5": "/dev/nvidia5"},
		},
		testGPU6Key: {
			UUID:       testGPU6Key,
			Vendor:     constants.AcceleratorVendorNvidia,
			Index:      6,
			DeviceNode: map[string]string{"/dev/nvidia6": "/dev/nvidia6"},
		},
	}
	devCtrl := &stubDeviceController{devices: devices}
	b := newWorkerSyncTestBackend(t)
	b.deviceController = devCtrl

	resName := constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0"
	podB := newIndexConflictPod("watermark", "uid-watermark", resName, "1", testGPU6Key)
	b.podCacher.onPodAdd(podB)

	// Write a kubelet checkpoint where watermark actually received GPU 5.
	response, err := proto.Marshal(&pluginapi.ContainerAllocateResponse{
		Envs: map[string]string{
			constants.NvidiaVisibleAllDeviceEnv: testGPU5UUID,
		},
	})
	require.NoError(t, err)
	entry := checkpoint.PodDevicesEntry{
		PodUID:        string(podB.UID),
		ContainerName: "vllm-worker",
		ResourceName:  resName,
		DeviceIDs:     checkpoint.DevicesPerNUMA{-1: {"0-2"}},
		AllocResp:     response,
	}
	state := checkpoint.New([]checkpoint.PodDevicesEntry{entry}, nil)
	data, err := state.MarshalCheckpoint()
	require.NoError(t, err)
	b.checkpointPath = filepath.Join(t.TempDir(), "kubelet_internal_checkpoint")
	require.NoError(t, os.WriteFile(b.checkpointPath, data, 0600))

	var observed *api.WorkerInfo
	b.reconcileWorkers(framework.WorkerChangeHandler{
		OnAdd:    func(info *api.WorkerInfo) { observed = info },
		OnUpdate: func(_, info *api.WorkerInfo) { observed = info },
	})
	require.NotNil(t, observed)
	require.True(t, observed.AllocationConfirmed)
	// Accounting must reflect the actual device in kubelet's checkpoint (GPU 5), not blindly GPU 6.
	assert.Equal(t, []string{testGPU5Key}, observed.AllocatedDevices)
}

// Regression test for M2: when Pod A finished and kubelet recycled dummy device
// "0-1" to a new Pod B while Pod A is still cached as Running (informer lag),
// stale servedDevices for Pod A must NOT hijack Pod B's Allocate call.
func TestDevicePluginAllocate_DoesNotMatchRecycledDeviceIDToStaleRunningPod(t *testing.T) {
	b, plugins, _ := newIndexConflictFixture(t)
	dp := plugins[1]
	resName := constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0"

	podA := newIndexConflictPod("pod-a", "uid-pod-a", resName, "1", testGPU5Key)
	b.podCacher.onPodAdd(podA)

	// Pod A received "0-1" and was recorded in servedDevices.
	respA, err := dp.Allocate(t.Context(), &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-1"}}},
	})
	require.NoError(t, err)
	assert.Equal(t, testGPU5UUID, respA.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv])

	// Pod A transitioned to Running; kubelet later finished Pod A and freed "0-1"
	// (so kubelet pod-resources reports 0 devices for Pod A), while informer still
	// shows Pod A as Running. Pod B now gets recycled "0-1".
	podARunning := podA.DeepCopy()
	podARunning.Status.Phase = corev1.PodRunning
	b.podCacher.onPodUpdate(podA, podARunning)

	podB := newIndexConflictPod("pod-b", "uid-pod-b", resName, "1", testGPU6Key)
	b.podCacher.onPodAdd(podB)

	dp.allocatedPodDevices = func(context.Context) (map[types.NamespacedName]map[string][]string, error) {
		return map[types.NamespacedName]map[string][]string{}, nil
	}

	respB, err := dp.Allocate(t.Context(), &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-1"}}},
	})
	require.NoError(t, err)
	assert.Equal(t, testGPU6UUID, respB.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv],
		"recycled dummy device ID must go to pending Pod B, never stale Running Pod A")
}

// Regression test for M3: transient kubelet pod-resources RPC failures retry
// inside Allocate rather than immediately failing Pod admission.
func TestDevicePluginAllocate_RetriesTransientKubeletQueryError(t *testing.T) {
	b, plugins, _ := newIndexConflictFixture(t)
	dp := plugins[1]
	resName := constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0"

	podB := newIndexConflictPod("pod-b", "uid-pod-b", resName, "1", testGPU6Key)
	b.podCacher.onPodAdd(podB)

	attempts := 0
	dp.allocatedPodDevices = func(context.Context) (map[types.NamespacedName]map[string][]string, error) {
		attempts++
		if attempts == 1 {
			return nil, os.ErrDeadlineExceeded
		}
		return map[types.NamespacedName]map[string][]string{}, nil
	}

	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	respB, err := dp.Allocate(ctx, &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIds: []string{"0-1"}}},
	})
	require.NoError(t, err)
	assert.Equal(t, testGPU6UUID, respB.ContainerResponses[0].Envs[constants.NvidiaVisibleAllDeviceEnv])
	assert.GreaterOrEqual(t, attempts, 2)
}
