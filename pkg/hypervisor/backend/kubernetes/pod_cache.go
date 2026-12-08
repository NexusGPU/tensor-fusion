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

package kubernetes

import (
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/NexusGPU/tensor-fusion/pkg/hypervisor/api"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/cache"
	"k8s.io/klog/v2"
)

// workerInfoSubscriber represents a subscriber waiting for worker info for a specific pod index
type workerInfoSubscriber struct {
	ch chan *api.WorkerInfo
}

const (
	subscriberTimeout     = 45 * time.Second
	resolverRetryInterval = 500 * time.Millisecond
)

type indexChangeSubscriber struct {
	ch chan struct{}
}

type allocationCandidate struct {
	pod        *corev1.Pod
	workerInfo *api.WorkerInfo
}

// PodCacheManager manages pod watching and worker information extraction
type PodCacheManager struct {
	ctx        context.Context
	clientset  *kubernetes.Clientset
	restConfig *rest.Config
	nodeName   string

	mu                sync.RWMutex
	cachedPod         map[string]*corev1.Pod  // key: pod UID
	indexToWorkerInfo map[int]*api.WorkerInfo // key: pod index annotation

	stopCh          chan struct{}
	workerChangedCh chan struct{}
	dirtyIndicesMu  sync.Mutex
	dirtyIndices    map[int]struct{}

	// Pub/Sub mechanism for waiting on worker info by index
	subscribersMu     sync.RWMutex
	indexSubscribers  map[int]map[*workerInfoSubscriber]struct{}  // key: pod index
	changeSubscribers map[int]map[*indexChangeSubscriber]struct{} // key: pod index

	podSubscribersMu sync.RWMutex
	podSubscribers   map[string]chan<- *api.WorkerInfo
}

// NewPodCacheManager creates a new pod cache manager
func NewPodCacheManager(ctx context.Context, restConfig *rest.Config, nodeName string) (*PodCacheManager, error) {
	clientset, err := kubernetes.NewForConfig(restConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to create kubernetes clientset: %w", err)
	}

	kc := &PodCacheManager{
		ctx:               ctx,
		clientset:         clientset,
		restConfig:        restConfig,
		nodeName:          nodeName,
		cachedPod:         make(map[string]*corev1.Pod, 32),
		indexToWorkerInfo: make(map[int]*api.WorkerInfo, 32),
		stopCh:            make(chan struct{}),
		workerChangedCh:   make(chan struct{}, 1),
		indexSubscribers:  make(map[int]map[*workerInfoSubscriber]struct{}),
		changeSubscribers: make(map[int]map[*indexChangeSubscriber]struct{}),
		podSubscribers:    make(map[string]chan<- *api.WorkerInfo),
	}

	// Start the Pub/Sub event bus goroutine
	go kc.runWorkerChangeEventBus()

	return kc, nil
}

// Start starts watching pods on this node
func (kc *PodCacheManager) Start() error {
	// Create a field selector to watch only pods on this node
	fieldSelector := fields.OneTermEqualSelector("spec.nodeName", kc.nodeName).String()

	// Create a label selector for TensorFusion worker pods on this node.
	// Worker pods are the source of allocation metadata for device plugin index lookup.
	labelSelector := labels.Set{
		constants.LabelComponent: constants.ComponentWorker,
	}.AsSelector().String()

	// Create list watcher
	lw := &cache.ListWatch{
		ListFunc: func(options metav1.ListOptions) (runtime.Object, error) {
			options.FieldSelector = fieldSelector
			options.LabelSelector = labelSelector
			return kc.clientset.CoreV1().Pods(metav1.NamespaceAll).List(kc.ctx, options)
		},
		WatchFunc: func(options metav1.ListOptions) (watch.Interface, error) {
			options.FieldSelector = fieldSelector
			options.LabelSelector = labelSelector
			return kc.clientset.CoreV1().Pods(metav1.NamespaceAll).Watch(kc.ctx, options)
		},
	}

	// Create informer
	_, controller := cache.NewInformerWithOptions(cache.InformerOptions{
		ListerWatcher: lw,
		ObjectType:    &corev1.Pod{},
		ResyncPeriod:  0,
		Handler: cache.ResourceEventHandlerFuncs{
			AddFunc:    kc.onPodAdd,
			UpdateFunc: kc.onPodUpdate,
			DeleteFunc: kc.onPodDelete,
		},
	})

	// Start the informer
	go controller.Run(kc.stopCh)
	if !cache.WaitForCacheSync(kc.ctx.Done(), controller.HasSynced) {
		return fmt.Errorf("failed to sync worker pod cache on node %s", kc.nodeName)
	}

	klog.Infof(
		"Started watching worker pods on node %s with label %s=%s",
		kc.nodeName,
		constants.LabelComponent,
		constants.ComponentWorker,
	)
	return nil
}

// Stop stops the pod cache manager
func (kc *PodCacheManager) Stop() {
	klog.Info("Stopping pod cache manager")
	close(kc.stopCh)
}

// onPodAdd handles pod addition and update events.
func (kc *PodCacheManager) onPodAdd(obj any) {
	pod := obj.(*corev1.Pod)
	kc.mu.Lock()
	oldPod := kc.cachedPod[string(pod.UID)]
	kc.cachedPod[string(pod.UID)] = pod
	kc.refreshPodIndicesLocked(oldPod, pod)
	kc.mu.Unlock()

	workerInfo, index, err := kc.extractWorkerInfo(pod)
	if err != nil {
		kc.notifyWorkerChanged(nil)
		klog.Error(err, "Failed to extract worker info for pod", "pod", pod.Name, "namespace", pod.Namespace)
		return
	}
	kc.notifyWorkerChanged(workerInfo)
	klog.Infof("Pod %s/%s added to pending, state: %s node index: %s", pod.Namespace, pod.Name, workerInfo.Status, index)
}

// onPodUpdate handles pod update events using the previous cached Pod to
// rebuild the old index as well as the new one.
func (kc *PodCacheManager) onPodUpdate(_, newObj any) {
	kc.onPodAdd(newObj)
}

// refreshPodIndicesLocked invalidates stale mappings even if worker metadata
// is malformed, and wakes subscribers if a duplicate-index conflict cleared or
// a pod claiming an index changed state.
// The caller must hold kc.mu and update cachedPod first.
func (kc *PodCacheManager) refreshPodIndicesLocked(pods ...*corev1.Pod) {
	seen := make(map[int]struct{}, 4)
	for _, pod := range pods {
		if pod == nil {
			continue
		}
		for _, index := range podClaimedIndices(pod) {
			if _, ok := seen[index]; ok {
				continue
			}
			seen[index] = struct{}{}
			kc.refreshIndexWorkerInfoLocked(index)
		}
	}
	if len(seen) > 0 {
		kc.dirtyIndicesMu.Lock()
		if kc.dirtyIndices == nil {
			kc.dirtyIndices = make(map[int]struct{}, len(seen))
		}
		for idx := range seen {
			kc.dirtyIndices[idx] = struct{}{}
		}
		kc.dirtyIndicesMu.Unlock()
		select {
		case kc.workerChangedCh <- struct{}{}:
		default:
		}
	}
}

// onPodDelete handles pod deletion events
func (kc *PodCacheManager) onPodDelete(obj any) {
	pod, ok := obj.(*corev1.Pod)
	if !ok {
		// Handle deleted final state unknown
		tombstone, ok := obj.(cache.DeletedFinalStateUnknown)
		if !ok {
			klog.Errorf("Unexpected object type, can not parsed to Pod: %T", obj)
			return
		}
		pod, ok = tombstone.Obj.(*corev1.Pod)
		if !ok {
			klog.Errorf("Tombstone contained object that is not a pod: %T", tombstone.Obj)
			return
		}
	}

	kc.mu.Lock()
	podUID := string(pod.UID)
	cachedPod := kc.cachedPod[podUID]
	delete(kc.cachedPod, podUID)
	kc.refreshPodIndicesLocked(cachedPod, pod)
	kc.mu.Unlock()

	workerInfo, index, err := kc.extractWorkerInfo(pod)
	if err != nil {
		kc.notifyWorkerChanged(nil)
		klog.Error(err, "Failed to extract worker info for pod", "pod", pod.Name, "namespace", pod.Namespace)
		return
	}
	workerInfo.DeletedAt = time.Now().UnixMilli()
	kc.notifyWorkerChanged(workerInfo)
	klog.Infof(
		"Pod %s/%s (UID: %s) deleted. state: %s node index: %s",
		pod.Namespace,
		pod.Name,
		pod.UID,
		workerInfo.Status,
		index,
	)

}

// refreshIndexWorkerInfoLocked rebuilds the index entry from the current Pod
// cache. The caller must hold kc.mu. A single ready worker is safe to publish;
// zero or multiple active pending pods claiming the same index (by annotation
// or Spec resource limit) leaves the index unavailable so the device plugin
// cannot allocate a device for an ambiguous Pod.
func (kc *PodCacheManager) refreshIndexWorkerInfoLocked(podIndex int) {
	var candidate *api.WorkerInfo
	activeClaimants := 0
	for _, pod := range kc.cachedPod {
		if !podMatchesIndexAndResource(pod, "", podIndex) {
			continue
		}
		if utils.IsPodRunning(pod) || utils.IsPodStopped(pod) || !pod.DeletionTimestamp.IsZero() {
			continue
		}
		activeClaimants++
		if activeClaimants > 1 {
			delete(kc.indexToWorkerInfo, podIndex)
			klog.Warningf(
				"Multiple active pending worker Pods claim the same index; waiting for conflict: index=%d",
				podIndex,
			)
			return
		}
		workerInfo, _, err := kc.extractWorkerInfo(pod)
		if err != nil || !workerInfoReadyForAllocation(workerInfo) {
			continue
		}
		candidate = workerInfo
	}

	if candidate == nil {
		delete(kc.indexToWorkerInfo, podIndex)
		return
	}
	kc.indexToWorkerInfo[podIndex] = candidate
}

// runWorkerChangeEventBus runs a standalone goroutine that consumes workerChangedCh
// and notifies all subscribers when worker information changes for their requested index
func (kc *PodCacheManager) runWorkerChangeEventBus() {
	for {
		select {
		case <-kc.stopCh:
			return
		case <-kc.ctx.Done():
			return
		case <-kc.workerChangedCh:
			// Worker information changed, check if any subscribers are waiting
			kc.notifySubscribers()
		}
	}
}

// notifySubscribers checks all subscribers and sends worker info if available
func (kc *PodCacheManager) notifySubscribers() {
	kc.subscribersMu.Lock()
	defer kc.subscribersMu.Unlock()

	kc.mu.RLock()
	defer kc.mu.RUnlock()

	// Iterate through all subscribed indices
	for podIndex, subs := range kc.indexSubscribers {
		// Check if worker info is now available for this index
		if workerInfo, exists := kc.indexToWorkerInfo[podIndex]; exists && workerInfoReadyForAllocation(workerInfo) {
			// Notify all subscribers for this index
			for sub := range subs {
				select {
				case sub.ch <- workerInfo:
					// Successfully sent, remove subscriber
					delete(subs, sub)
					close(sub.ch)
				default:
					// Channel is full or closed, skip
				}
			}
			// Clean up empty subscriber set
			if len(subs) == 0 {
				delete(kc.indexSubscribers, podIndex)
			}
		}
	}

	// Wake only resolver-based subscribers whose claimed index changed.
	kc.dirtyIndicesMu.Lock()
	dirty := kc.dirtyIndices
	kc.dirtyIndices = nil
	kc.dirtyIndicesMu.Unlock()
	for podIndex := range dirty {
		for sub := range kc.changeSubscribers[podIndex] {
			select {
			case sub.ch <- struct{}{}:
			default:
			}
		}
	}
}

func (kc *PodCacheManager) notifyWorkerChanged(workerInfo *api.WorkerInfo) {
	kc.podSubscribersMu.Lock()
	defer kc.podSubscribersMu.Unlock()
	for _, subscriber := range kc.podSubscribers {
		select {
		case subscriber <- workerInfo:
		default:
			// The pending wakeup will reconcile the latest Pod cache, including
			// deletions. Individual event payloads are not used for reconciliation.
			klog.V(5).Info("Worker state reconciliation is already pending")
		}
	}
}

func (kc *PodCacheManager) RegisterWorkerInfoSubscriber(name string, subscriber chan<- *api.WorkerInfo) {
	kc.podSubscribersMu.Lock()
	defer kc.podSubscribersMu.Unlock()
	if _, exists := kc.podSubscribers[name]; exists {
		klog.Errorf("Worker info subscriber for %s already registered", name)
		return
	}
	kc.podSubscribers[name] = subscriber
	klog.Infof("Registered worker info subscriber for %s", name)
}

func (kc *PodCacheManager) UnregisterWorkerInfoSubscriber(name string) {
	kc.podSubscribersMu.Lock()
	defer kc.podSubscribersMu.Unlock()
	delete(kc.podSubscribers, name)
	klog.Infof("Unregistered worker info subscriber for %s", name)
}

// GetWorkerInfoForAllocationByIndex finds a pod by its index annotation and extracts worker info
// It implements a Pub/Sub pattern where callers subscribe to worker info changes for a specific pod index.
// If worker info is already available, it returns immediately. Otherwise, it waits for up to 10 minutes
// for the worker info to become available.
func (kc *PodCacheManager) GetWorkerInfoForAllocationByIndex(podIndex int) (*api.WorkerInfo, error) {
	return kc.getWorkerInfoForAllocationByIndex(kc.ctx, podIndex)
}

func (kc *PodCacheManager) getWorkerInfoForAllocationByIndex(
	ctx context.Context, podIndex int,
) (*api.WorkerInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// First, check if worker info is already available (fast path)
	kc.mu.RLock()
	if workerInfo, exists := kc.indexToWorkerInfo[podIndex]; exists && workerInfoReadyForAllocation(workerInfo) {
		kc.mu.RUnlock()
		return workerInfo, nil
	}
	kc.mu.RUnlock()

	// Worker info not available yet, subscribe to changes
	subscriber := &workerInfoSubscriber{
		ch: make(chan *api.WorkerInfo, 1),
	}

	// Register subscriber (hold lock only during registration, not during wait)
	kc.subscribersMu.Lock()
	if _, exists := kc.indexSubscribers[podIndex]; !exists {
		kc.indexSubscribers[podIndex] = make(map[*workerInfoSubscriber]struct{})
	}
	kc.indexSubscribers[podIndex][subscriber] = struct{}{}
	kc.subscribersMu.Unlock()

	// Double-check after registration to avoid race condition where pod arrived
	// between our first check and subscriber registration
	kc.mu.RLock()
	if workerInfo, exists := kc.indexToWorkerInfo[podIndex]; exists && workerInfoReadyForAllocation(workerInfo) {
		kc.mu.RUnlock()
		kc.unregisterSubscriber(podIndex, subscriber)
		return workerInfo, nil
	}
	kc.mu.RUnlock()

	timeoutTimer := time.NewTimer(subscriberTimeout)
	defer timeoutTimer.Stop()

	select {
	case workerInfo := <-subscriber.ch:
		// Worker info received
		if workerInfo == nil {
			return nil, fmt.Errorf("worker info channel closed for pod index %d", podIndex)
		}
		return workerInfo, nil
	case <-timeoutTimer.C:
		// Timeout reached
		kc.unregisterSubscriber(podIndex, subscriber)
		return nil, fmt.Errorf("timeout waiting for worker info for pod index %d after %v", podIndex, subscriberTimeout)
	case <-ctx.Done():
		kc.unregisterSubscriber(podIndex, subscriber)
		return nil, fmt.Errorf("waiting for worker info for pod index %d: %w", podIndex, ctx.Err())
	case <-kc.ctx.Done():
		// Context cancelled
		kc.unregisterSubscriber(podIndex, subscriber)
		return nil, fmt.Errorf("context cancelled while waiting for worker info for pod index %d", podIndex)
	case <-kc.stopCh:
		// Pod cache manager stopped
		kc.unregisterSubscriber(podIndex, subscriber)
		return nil, fmt.Errorf("pod cache manager stopped while waiting for worker info for pod index %d", podIndex)
	}
}

func workerInfoReadyForAllocation(workerInfo *api.WorkerInfo) bool {
	if workerInfo == nil {
		return false
	}
	if workerInfo.Status != api.WorkerStatusDeviceAllocating {
		return false
	}
	return len(workerInfo.AllocatedDevices) > 0
}

// unregisterSubscriber removes a subscriber from the subscribers map
func (kc *PodCacheManager) unregisterSubscriber(podIndex int, sub *workerInfoSubscriber) {
	kc.subscribersMu.Lock()
	defer kc.subscribersMu.Unlock()

	if subs, exists := kc.indexSubscribers[podIndex]; exists {
		if _, stillSubscribed := subs[sub]; stillSubscribed {
			delete(subs, sub)
			// Close channel - safe because we just removed it from map, so event bus won't close it
			close(sub.ch)
		}
		// Clean up empty subscriber set
		if len(subs) == 0 {
			delete(kc.indexSubscribers, podIndex)
		}
	}
}

// GetPodByUID retrieves a pod from the cache by its UID
func (kc *PodCacheManager) GetPodByUID(podUID string) *corev1.Pod {
	kc.mu.RLock()
	defer kc.mu.RUnlock()
	return kc.cachedPod[podUID]
}

func (kc *PodCacheManager) cachedIndexWorkerInfo(podIndex int, workerUID string) *api.WorkerInfo {
	kc.mu.RLock()
	defer kc.mu.RUnlock()
	if info, ok := kc.indexToWorkerInfo[podIndex]; ok && info != nil && info.WorkerUID == workerUID {
		return info
	}
	return nil
}

// extractWorkerInfo extracts worker information from pod annotations using the common utility function
func (kc *PodCacheManager) extractWorkerInfo(pod *corev1.Pod) (*api.WorkerInfo, string, error) {
	// Use common utility function to extract pod worker info
	index := pod.Annotations[constants.PodIndexAnnotation]
	allocRequest, msg, err := utils.ComposeAllocationRequest(kc.ctx, pod)
	if err != nil {
		klog.Error(
			err,
			"Failed to compose allocation request for existing worker Pod, annotation may not be valid",
			"pod",
			pod.Name,
			"msg",
			msg,
		)
		return nil, index, err
	}

	status := api.WorkerStatusPending
	if utils.IsPodRunning(pod) {
		status = api.WorkerStatusRunning
	} else if utils.IsPodStopped(pod) {
		status = api.WorkerStatusTerminated
	} else {
		// Must be PodPending state, check if can allocate device (use annotation index to check if index-lock released)
		if index != "" {
			status = api.WorkerStatusDeviceAllocating
		}
	}
	info := &api.WorkerInfo{
		WorkerUID:  string(pod.UID),
		Status:     status,
		WorkerName: pod.Name,
		Namespace:  pod.Namespace,

		AllocatedDevices: allocRequest.GPUNames,
		IsolationMode:    allocRequest.Isolation,
		QoS:              allocRequest.QoS,

		Requests: allocRequest.Request,
		Limits:   allocRequest.Limit,

		PartitionTemplateID: allocRequest.PartitionTemplateID,

		WorkloadName:      allocRequest.WorkloadNameNamespace.Name,
		WorkloadNamespace: allocRequest.WorkloadNameNamespace.Namespace,

		Labels:      pod.Labels,
		Annotations: pod.Annotations,
	}
	return info, index, nil
}

// GetAllPods returns all pods currently in the cache
func (kc *PodCacheManager) GetAllPods() map[string]*corev1.Pod {
	kc.mu.RLock()
	defer kc.mu.RUnlock()

	result := make(map[string]*corev1.Pod, len(kc.cachedPod))
	for k, v := range kc.cachedPod {
		result[k] = v
	}
	return result
}

// findAllocationCandidates returns all active (non-stopped, non-deleting) Pods
// claiming (resourceName, podIndex), matching by Spec resource limit first (so
// Pods bound without the PodIndexAnnotation still participate in lookup and
// conflict detection) and falling back to PodIndexAnnotation only when a Pod
// declares no index resource in Spec.
func (kc *PodCacheManager) findAllocationCandidates(resourceName string, podIndex int) []allocationCandidate {
	kc.mu.RLock()
	defer kc.mu.RUnlock()

	var candidates []allocationCandidate
	for _, pod := range kc.cachedPod {
		if pod == nil || utils.IsPodStopped(pod) || !pod.DeletionTimestamp.IsZero() {
			continue
		}
		if !podMatchesIndexAndResource(pod, resourceName, podIndex) {
			continue
		}
		info, _, err := kc.extractWorkerInfo(pod)
		if err != nil {
			// Still surface the candidate with nil workerInfo so ambiguity is visible
			// when another pod shares the same index.
			candidates = append(candidates, allocationCandidate{pod: pod})
			continue
		}
		candidates = append(candidates, allocationCandidate{pod: pod, workerInfo: info})
	}
	return candidates
}

// waitForPodCacheResolution runs resolve immediately and, if not yet resolved,
// re-runs it on every pod cache change for podIndex (and on a short retry
// ticker so transient kubelet RPC errors recover without failing admission)
// until resolved, fatal error, or timeout.
//
// Convention for resolve:
//   - done=true, err==nil: resolved, return workerInfo.
//   - done=true, err!=nil: fatal error, abort immediately.
//   - done=false, err!=nil: transient error, keep waiting and surface err on timeout.
func (kc *PodCacheManager) waitForPodCacheResolution(
	ctx context.Context,
	podIndex int,
	resolve func() (*api.WorkerInfo, bool, error),
) (*api.WorkerInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var lastErr error
	if info, done, err := resolve(); done {
		return info, err
	} else if err != nil {
		lastErr = err
	}

	sub := &indexChangeSubscriber{ch: make(chan struct{}, 1)}
	kc.subscribersMu.Lock()
	if kc.changeSubscribers == nil {
		kc.changeSubscribers = make(map[int]map[*indexChangeSubscriber]struct{})
	}
	if _, exists := kc.changeSubscribers[podIndex]; !exists {
		kc.changeSubscribers[podIndex] = make(map[*indexChangeSubscriber]struct{})
	}
	kc.changeSubscribers[podIndex][sub] = struct{}{}
	kc.subscribersMu.Unlock()

	defer func() {
		kc.subscribersMu.Lock()
		if subs, exists := kc.changeSubscribers[podIndex]; exists {
			delete(subs, sub)
			if len(subs) == 0 {
				delete(kc.changeSubscribers, podIndex)
			}
		}
		kc.subscribersMu.Unlock()
	}()

	// Re-check after subscribing to close the race with concurrent onPodAdd/Update.
	if info, done, err := resolve(); done {
		return info, err
	} else if err != nil {
		lastErr = err
	}

	timeout := subscriberTimeout
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	retryTicker := time.NewTicker(resolverRetryInterval)
	defer retryTicker.Stop()

	for {
		select {
		case <-sub.ch:
			if info, done, err := resolve(); done {
				return info, err
			} else if err != nil {
				lastErr = err
			}
		case <-retryTicker.C:
			if info, done, err := resolve(); done {
				return info, err
			} else if err != nil {
				lastErr = err
			}
		case <-timer.C:
			if lastErr != nil {
				return nil, fmt.Errorf("timeout waiting for worker info for pod index %d after %v (last error: %w)",
					podIndex, timeout, lastErr)
			}
			return nil, fmt.Errorf("timeout waiting for worker info for pod index %d after %v", podIndex, timeout)
		case <-ctx.Done():
			return nil, fmt.Errorf("waiting for worker info for pod index %d: %w", podIndex, ctx.Err())
		case <-kc.ctx.Done():
			return nil, fmt.Errorf("context cancelled while waiting for worker info for pod index %d", podIndex)
		case <-kc.stopCh:
			return nil, fmt.Errorf("pod cache manager stopped while waiting for worker info for pod index %d", podIndex)
		}
	}
}

// podClaimedIndices returns all deduplicated integer indices a Pod claims via
// its Spec resource limits and/or its PodIndexAnnotation.
func podClaimedIndices(pod *corev1.Pod) []int {
	if pod == nil {
		return nil
	}
	var indices []int
	add := func(idx int) {
		if idx > 0 && !slices.Contains(indices, idx) {
			indices = append(indices, idx)
		}
	}
	if idx, err := strconv.Atoi(pod.Annotations[constants.PodIndexAnnotation]); err == nil {
		add(idx)
	}
	for _, containers := range [][]corev1.Container{pod.Spec.InitContainers, pod.Spec.Containers} {
		for _, c := range containers {
			for resName, qty := range c.Resources.Limits {
				if idx, ok := parseIndexResourceLimit(string(resName), qty.Value()); ok {
					add(idx)
				}
			}
		}
	}
	return indices
}

// podMatchesIndexAndResource reports whether pod claims podIndex (and, when
// resourceName is non-empty, specifically under resourceName). Pods that declare
// index resources in Spec are matched strictly by Spec so v1 legacy resources
// (tensor-fusion.ai/index) and v2 resources (tensor-fusion.ai/index_0..f) stay
// isolated and missing annotations never hide a pod from conflict detection.
func podMatchesIndexAndResource(pod *corev1.Pod, resourceName string, podIndex int) bool {
	if pod == nil || podIndex <= 0 {
		return false
	}
	hasSpecClaim := false
	for _, containers := range [][]corev1.Container{pod.Spec.InitContainers, pod.Spec.Containers} {
		for _, c := range containers {
			for resName, qty := range c.Resources.Limits {
				key := string(resName)
				idx, ok := parseIndexResourceLimit(key, qty.Value())
				if !ok {
					continue
				}
				hasSpecClaim = true
				if idx == podIndex && (resourceName == "" || key == resourceName) {
					return true
				}
			}
		}
	}
	if hasSpecClaim {
		return false
	}
	// Fallback for synthetic test Pods without Spec container limits.
	idx, err := strconv.Atoi(pod.Annotations[constants.PodIndexAnnotation])
	return err == nil && idx == podIndex
}

func parseIndexResourceLimit(resourceName string, qty int64) (int, bool) {
	if qty <= 0 {
		return 0, false
	}
	if resourceName == constants.PodIndexAnnotation {
		if qty > constants.LegacyIndexDeviceCount {
			return 0, false
		}
		return int(qty), true
	}
	prefix := constants.PodIndexAnnotation + constants.PodIndexDelimiter
	if !strings.HasPrefix(resourceName, prefix) {
		return 0, false
	}
	bucketStr := strings.TrimPrefix(resourceName, prefix)
	bucket, err := strconv.ParseInt(bucketStr, 16, 64)
	if err != nil || bucket < 0 || bucket >= constants.IndexKeyLength || qty > constants.IndexModLength {
		return 0, false
	}
	return int(qty) + int(bucket)*constants.IndexModLength, true
}
