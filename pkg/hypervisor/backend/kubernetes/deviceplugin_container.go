package kubernetes

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/NexusGPU/tensor-fusion/pkg/hypervisor/api"
	"github.com/NexusGPU/tensor-fusion/pkg/hypervisor/worker"
	"google.golang.org/grpc"
	"google.golang.org/grpc/backoff"
	"google.golang.org/grpc/credentials/insecure"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/klog/v2"
	podresv1 "k8s.io/kubelet/pkg/apis/podresources/v1"
)

const kubeletPodResourcesTimeout = 5 * time.Second

// containerExposure returns the environment variables and device nodes for the
// container that this Allocate call is for.
//
// A worker's allocation covers the whole Pod. When several containers of a Pod
// ask for GPUs of their own, the scheduler records which GPUs belong to which
// container in the container-gpus annotation, and each container must see
// only its share. Without that annotation every container sees the Pod's
// devices, as before.
//
// kubelet does not say which container an Allocate call is for, and all
// containers of a Pod claim the same index. The container is therefore the
// first one, in the order kubelet allocates (init containers, then
// containers), that kubelet has not recorded devices for yet. Any doubt is an
// error, which kubelet retries: a guess could hand a container the GPUs of
// another one.
func (dp *DevicePlugin) containerExposure(
	ctx context.Context, allocation *api.WorkerAllocation, requestedIDs []string,
) (map[string]string, []*api.DeviceSpec, error) {
	info := allocation.WorkerInfo
	if info == nil || info.Annotations[constants.ContainerGPUsAnnotation] == "" {
		return allocation.Envs, allocation.Devices, nil
	}
	var containerGPUs map[string][]string
	if err := json.Unmarshal([]byte(info.Annotations[constants.ContainerGPUsAnnotation]), &containerGPUs); err != nil {
		return nil, nil, fmt.Errorf("invalid %s annotation: %w", constants.ContainerGPUsAnnotation, err)
	}

	pod := dp.kubeletClient.GetPodByUID(info.WorkerUID)
	if pod == nil {
		return nil, nil, fmt.Errorf("pod of worker %s is not in the cache", info.WorkerUID)
	}
	containerName, err := dp.allocatingContainer(ctx, pod, requestedIDs)
	if err != nil {
		return nil, nil, err
	}
	gpuIDs, ok := containerGPUs[containerName]
	if !ok {
		// Not a container the scheduler split GPUs for, e.g. the sidecar worker.
		return allocation.Envs, allocation.Devices, nil
	}

	if len(allocation.DeviceInfos) != len(info.AllocatedDevices) {
		return nil, nil, fmt.Errorf("worker %s has %d devices for %d allocated GPUs",
			info.WorkerUID, len(allocation.DeviceInfos), len(info.AllocatedDevices))
	}
	own := make([]*api.DeviceInfo, 0, len(gpuIDs))
	for i, name := range info.AllocatedDevices {
		if slices.ContainsFunc(gpuIDs, func(id string) bool { return strings.EqualFold(id, name) }) {
			own = append(own, allocation.DeviceInfos[i])
		}
	}
	if len(own) != len(gpuIDs) {
		return nil, nil, fmt.Errorf("container %s of worker %s is assigned GPUs %v, which are not all among the Pod's %v",
			containerName, info.WorkerUID, gpuIDs, info.AllocatedDevices)
	}

	isPartitioned := info.IsolationMode == tfv1.IsolationModePartitioned && info.PartitionTemplateID != ""
	podEnvs, _ := worker.DeviceExposure(allocation.DeviceInfos, isPartitioned)
	ownEnvs, ownDevices := worker.DeviceExposure(own, isPartitioned)
	envs := maps.Clone(allocation.Envs)
	for name := range podEnvs {
		delete(envs, name)
	}
	maps.Copy(envs, ownEnvs)

	klog.Infof("Container %s of pod %s/%s gets GPUs %v out of the Pod's %v",
		containerName, pod.Namespace, pod.Name, gpuIDs, info.AllocatedDevices)
	return envs, ownDevices, nil
}

// allocatingContainer names the container of pod that kubelet is allocating
// requestedIDs of this plugin's resource for.
func (dp *DevicePlugin) allocatingContainer(
	ctx context.Context, pod *corev1.Pod, requestedIDs []string,
) (string, error) {
	var claimants []string
	for _, containers := range [][]corev1.Container{pod.Spec.InitContainers, pod.Spec.Containers} {
		for _, container := range containers {
			if _, claims := container.Resources.Limits[corev1.ResourceName(dp.resourceName)]; claims {
				claimants = append(claimants, container.Name)
			}
		}
	}
	switch len(claimants) {
	case 0:
		return "", fmt.Errorf("no container of pod %s/%s claims %s", pod.Namespace, pod.Name, dp.resourceName)
	case 1:
		return claimants[0], nil
	}

	list := dp.allocatedContainerDevices
	if list == nil {
		list = dp.listAllocatedContainerDevices
	}
	allocated, err := list(ctx, pod.Namespace, pod.Name)
	if err != nil {
		return "", fmt.Errorf("list devices kubelet allocated to pod %s/%s: %w", pod.Namespace, pod.Name, err)
	}
	requested := slices.Sorted(slices.Values(requestedIDs))
	for name, ids := range allocated {
		if slices.Equal(slices.Sorted(slices.Values(ids)), requested) {
			return name, nil
		}
	}
	for _, name := range claimants {
		if len(allocated[name]) == 0 {
			return name, nil
		}
	}
	return "", fmt.Errorf("kubelet already allocated %s to every container of pod %s/%s",
		dp.resourceName, pod.Namespace, pod.Name)
}

// listAllocatedContainerDevices asks kubelet which devices of this plugin's
// resource it has allocated to each container of a Pod.
func (dp *DevicePlugin) listAllocatedContainerDevices(
	ctx context.Context, namespace, name string,
) (map[string][]string, error) {
	all, err := dp.listAllAllocatedPodDevices(ctx)
	if err != nil {
		return nil, err
	}
	key := types.NamespacedName{Namespace: namespace, Name: name}
	if containers, ok := all[key]; ok {
		return containers, nil
	}
	return map[string][]string{}, nil
}

func (dp *DevicePlugin) getPodResourcesClient() (podresv1.PodResourcesListerClient, error) {
	dp.podResourcesMu.Lock()
	defer dp.podResourcesMu.Unlock()
	if dp.podResourcesConn == nil {
		conn, err := grpc.NewClient("unix://"+upstreamKubeletPodResourcesSocket,
			grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithConnectParams(grpc.ConnectParams{
				Backoff: backoff.Config{
					BaseDelay:  100 * time.Millisecond,
					Multiplier: 1.6,
					Jitter:     0.2,
					MaxDelay:   2 * time.Second,
				},
				MinConnectTimeout: 2 * time.Second,
			}),
		)
		if err != nil {
			return nil, err
		}
		dp.podResourcesConn = conn
	}
	return podresv1.NewPodResourcesListerClient(dp.podResourcesConn), nil
}

func (dp *DevicePlugin) resetPodResourcesConn() {
	dp.podResourcesMu.Lock()
	defer dp.podResourcesMu.Unlock()
	if dp.podResourcesConn != nil {
		_ = dp.podResourcesConn.Close()
		dp.podResourcesConn = nil
	}
}

// listAllAllocatedPodDevices queries kubelet's pod-resources gRPC API for every
// Pod holding devices of dp.resourceName.
func (dp *DevicePlugin) listAllAllocatedPodDevices(
	ctx context.Context,
) (map[types.NamespacedName]map[string][]string, error) {
	client, err := dp.getPodResourcesClient()
	if err != nil {
		return nil, err
	}

	callCtx, cancel := context.WithTimeout(ctx, kubeletPodResourcesTimeout)
	defer cancel()
	resp, err := client.List(callCtx, &podresv1.ListPodResourcesRequest{})
	if err != nil {
		// Drop the cached connection so a kubelet restart reconnects cleanly
		// on the next retry without waiting for gRPC's long default backoff.
		dp.resetPodResourcesConn()
		return nil, err
	}
	allocated := make(map[types.NamespacedName]map[string][]string)
	for _, podResources := range resp.GetPodResources() {
		key := types.NamespacedName{
			Namespace: podResources.GetNamespace(),
			Name:      podResources.GetName(),
		}
		for _, container := range podResources.GetContainers() {
			for _, devices := range container.GetDevices() {
				if devices.GetResourceName() != dp.resourceName {
					continue
				}
				if allocated[key] == nil {
					allocated[key] = map[string][]string{}
				}
				allocated[key][container.GetName()] = append(
					allocated[key][container.GetName()],
					devices.GetDeviceIds()...,
				)
			}
		}
	}
	return allocated, nil
}

// readCheckpointAllocatedDevices reads per-Pod container device allocations for
// dp.resourceName from kubelet's device-plugin checkpoint file, keyed by Pod UID.
func (dp *DevicePlugin) readCheckpointAllocatedDevices() (map[string]map[string][]string, error) {
	entries, err := loadCheckpointEntries(dp.checkpointPath)
	if err != nil {
		return nil, err
	}
	byUID := make(map[string]map[string][]string)
	for _, entry := range entries {
		if entry.ResourceName != dp.resourceName || entry.PodUID == "" {
			continue
		}
		ids := entry.DeviceIDs.Devices().UnsortedList()
		if len(ids) == 0 {
			continue
		}
		if byUID[entry.PodUID] == nil {
			byUID[entry.PodUID] = map[string][]string{}
		}
		byUID[entry.PodUID][entry.ContainerName] = append(byUID[entry.PodUID][entry.ContainerName], ids...)
	}
	return byUID, nil
}

type kubeletAllocationSnapshot struct {
	byName        map[types.NamespacedName]map[string][]string
	byUID         map[string]map[string][]string
	authoritative bool
}

func (dp *DevicePlugin) queryKubeletAllocations(ctx context.Context) (kubeletAllocationSnapshot, error) {
	if dp.allocatedPodDevices != nil {
		byName, err := dp.allocatedPodDevices(ctx)
		if err != nil {
			return kubeletAllocationSnapshot{}, err
		}
		return kubeletAllocationSnapshot{byName: byName, authoritative: true}, nil
	}

	var snapshot kubeletAllocationSnapshot
	var firstErr error

	// Prefer UID-keyed checkpoint data when readable so same-name StatefulSet
	// replacements cannot merge device lists under one Namespace/Name key.
	if dp.checkpointPath != "" {
		if _, statErr := os.Stat(dp.checkpointPath); statErr == nil {
			byUID, err := dp.readCheckpointAllocatedDevices()
			if err == nil {
				snapshot.byUID = byUID
				snapshot.authoritative = true
			} else {
				firstErr = fmt.Errorf("read kubelet checkpoint for %s: %w", dp.resourceName, err)
			}
		}
	}

	if _, statErr := os.Stat(upstreamKubeletPodResourcesSocket); statErr == nil {
		byName, err := dp.listAllAllocatedPodDevices(ctx)
		if err == nil {
			snapshot.byName = byName
			snapshot.authoritative = true
		} else {
			rpcErr := fmt.Errorf("query kubelet pod-resources for %s: %w", dp.resourceName, err)
			klog.Warningf("%v", rpcErr)
			if firstErr == nil {
				firstErr = rpcErr
			}
		}
	}

	if !snapshot.authoritative && firstErr != nil {
		return kubeletAllocationSnapshot{}, firstErr
	}
	return snapshot, nil
}

func (dp *DevicePlugin) resolveWorkerForAllocation(
	ctx context.Context,
	podIndex int,
	requestedIDs []string,
) (*api.WorkerInfo, error) {
	requestedSorted := slices.Sorted(slices.Values(requestedIDs))

	return dp.kubeletClient.waitForPodCacheResolution(ctx, podIndex, func() (*api.WorkerInfo, bool, error) {
		candidates := dp.kubeletClient.findAllocationCandidates(dp.resourceName, podIndex)
		if len(candidates) == 0 {
			return nil, false, nil
		}

		snapshot, queryErr := dp.queryKubeletAllocations(ctx)
		if queryErr != nil {
			// Kubelet fails Pod admission (UnexpectedAdmissionError) if Allocate
			// returns an error. Return done=false so waitForPodCacheResolution
			// retries on its 500ms ticker until kubelet recovers or times out.
			return nil, false, queryErr
		}

		var unallocated []allocationCandidate
		for _, cand := range candidates {
			if cand.workerInfo == nil || len(cand.workerInfo.AllocatedDevices) == 0 {
				// Preserve compatibility with unit test fixtures that populate
				// indexToWorkerInfo directly without resource annotations on the Pod.
				if fallback := dp.kubeletClient.cachedIndexWorkerInfo(podIndex, string(cand.pod.UID)); fallback != nil {
					cand.workerInfo = fallback
				}
			}

			isCand, exactMatch := dp.evaluateCandidate(cand.pod, requestedSorted, snapshot)
			if exactMatch {
				if cand.workerInfo == nil || len(cand.workerInfo.AllocatedDevices) == 0 {
					return nil, false, nil
				}
				return cand.workerInfo, true, nil
			}
			if isCand {
				unallocated = append(unallocated, cand)
			}
		}

		switch len(unallocated) {
		case 0:
			// Every known pod claiming this index is already fully allocated under
			// different DevicesIds; wait for the newly bound pod to enter the cache.
			return nil, false, nil
		case 1:
			chosen := unallocated[0]
			if chosen.workerInfo == nil || len(chosen.workerInfo.AllocatedDevices) == 0 {
				// Waiting for gpu-device-ids annotation to arrive.
				return nil, false, nil
			}
			return chosen.workerInfo, true, nil
		default:
			names := make([]string, 0, len(unallocated))
			for _, cand := range unallocated {
				names = append(names, fmt.Sprintf("%s/%s(%s)", cand.pod.Namespace, cand.pod.Name, cand.pod.UID))
			}
			ambiguousErr := fmt.Errorf(
				"ambiguous allocation for %s index %d: multiple unallocated pods [%s]",
				dp.resourceName, podIndex, strings.Join(names, ", "),
			)
			klog.Warningf("%v; waiting for conflict to clear", ambiguousErr)
			return nil, false, ambiguousErr
		}
	})
}

func (dp *DevicePlugin) evaluateCandidate(
	pod *corev1.Pod,
	requestedSorted []string,
	snapshot kubeletAllocationSnapshot,
) (candidate bool, exactMatch bool) {
	needed := countClaimingContainers(pod, dp.resourceName)
	if needed == 0 {
		needed = 1
	}

	var kubeletContainers map[string][]string
	if snapshot.authoritative {
		// Prefer UID-keyed checkpoint lookup to avoid merging same-name Pods
		// during StatefulSet replacement; fall back to Namespace/Name from pod-resources.
		if snapshot.byUID != nil {
			kubeletContainers = snapshot.byUID[string(pod.UID)]
		}
		if len(kubeletContainers) == 0 && snapshot.byName != nil {
			kubeletContainers = snapshot.byName[types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}]
		}
		for _, ids := range kubeletContainers {
			if slices.Equal(slices.Sorted(slices.Values(ids)), requestedSorted) {
				return true, true
			}
		}
		if len(kubeletContainers) >= needed {
			return false, false
		}
	}

	// Never match a Running pod via in-memory servedDevices: once a Pod finished
	// and kubelet recycled its dummy device IDs to a new Pod, informer lag may
	// still show the old Pod as Running while kubelet's snapshot has already
	// dropped its devices.
	if pod.Status.Phase == corev1.PodRunning {
		return false, false
	}

	dp.servedMu.Lock()
	servedSets := dp.servedDevices[string(pod.UID)]
	matchedServed := false
	for _, ids := range servedSets {
		if slices.Equal(ids, requestedSorted) {
			matchedServed = true
			break
		}
	}
	servedCount := len(servedSets)
	dp.servedMu.Unlock()

	// Only trust in-memory servedDevices exactMatch when authoritative kubelet
	// state is absent OR still reports devices for this pod. If authoritative
	// kubelet state says this pod holds zero devices, its old dummy IDs have been
	// recycled and may now belong to another pod.
	if matchedServed && (!snapshot.authoritative || len(kubeletContainers) > 0) {
		return true, true
	}

	if !snapshot.authoritative && servedCount >= needed {
		return false, false
	}
	if snapshot.authoritative && len(kubeletContainers) > 0 && servedCount >= needed {
		return false, false
	}
	return true, false
}

func (dp *DevicePlugin) recordServedAllocation(workerUID string, requestedIDs []string) {
	sorted := slices.Sorted(slices.Values(requestedIDs))

	// Snapshot existing UIDs under servedMu, check cache outside servedMu to
	// avoid nested lock ordering between servedMu and PodCacheManager.mu.
	dp.servedMu.Lock()
	var existingUIDs []string
	for uid := range dp.servedDevices {
		if uid != workerUID {
			existingUIDs = append(existingUIDs, uid)
		}
	}
	dp.servedMu.Unlock()

	var staleUIDs []string
	if dp.kubeletClient != nil {
		for _, uid := range existingUIDs {
			p := dp.kubeletClient.GetPodByUID(uid)
			if p == nil || p.Status.Phase == corev1.PodRunning ||
				p.Status.Phase == corev1.PodSucceeded || p.Status.Phase == corev1.PodFailed {
				staleUIDs = append(staleUIDs, uid)
			}
		}
	}

	dp.servedMu.Lock()
	defer dp.servedMu.Unlock()
	if dp.servedDevices == nil {
		dp.servedDevices = make(map[string][][]string, 16)
	}
	for _, uid := range staleUIDs {
		delete(dp.servedDevices, uid)
	}
	for _, existing := range dp.servedDevices[workerUID] {
		if slices.Equal(existing, sorted) {
			return
		}
	}
	dp.servedDevices[workerUID] = append(dp.servedDevices[workerUID], sorted)
}

func countClaimingContainers(pod *corev1.Pod, resourceName string) int {
	if pod == nil || resourceName == "" {
		return 0
	}
	count := 0
	for _, containers := range [][]corev1.Container{pod.Spec.InitContainers, pod.Spec.Containers} {
		for _, c := range containers {
			if _, ok := c.Resources.Limits[corev1.ResourceName(resourceName)]; ok {
				count++
			}
		}
	}
	return count
}
