package expander

import (
	"context"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/config"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator/filter"
	"github.com/NexusGPU/tensor-fusion/internal/metrics"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/awslabs/operatorpkg/status"
	"github.com/samber/lo"
	"github.com/samber/lo/mutable"
	corev1 "k8s.io/api/core/v1"
	errors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/rand"
	"k8s.io/client-go/tools/events"
	resourcehelper "k8s.io/component-helpers/resource"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
	karpv1 "sigs.k8s.io/karpenter/pkg/apis/v1"
)

const (
	WaitingInFlightNodesPeriod = 20 * time.Second
	insufficientCapacityReason = "InsufficientCapacityError"
)

// nodePoolLaunchBackoff is how long a Karpenter NodePool is tried after the
// others once a NodeClaim created for it went away without becoming a node.
// Without it, a NodePool that only allows reserved capacity would be picked
// again for every expansion while its reservations are full, and the Pod would
// never reach the NodePool that can still launch. A variable so tests can
// shorten it.
var nodePoolLaunchBackoff = 10 * time.Minute

type NodeExpander struct {
	client                    client.Client
	scheduler                 *scheduler.Scheduler
	allocator                 *gpuallocator.GpuAllocator
	logger                    klog.Logger
	inFlightNodes             map[string][]*tfv1.GPU
	inFlightNodeClaims        sync.Map
	failedExpansionCandidates map[string]map[string]struct{}
	// failedLaunchNodePools: Karpenter NodePool name -> when a NodeClaim
	// created for it last went away without becoming a node. Guarded by mu.
	failedLaunchNodePools map[string]time.Time
	// reservedReplacements: GPUPool name -> the last node requested on
	// reserved capacity to replace a node billed by the hour, see
	// RequestReservedReplacement. Guarded by mu.
	reservedReplacements map[string]*reservedReplacementState
	preSchedulePods      map[string]*tfv1.AllocRequest
	preScheduleTimers    map[string]*time.Timer
	eventRecorder        events.EventRecorder
	eventReader          client.Reader
	activatePod          func(*corev1.Pod)
	mu                   sync.RWMutex
	ctx                  context.Context
}

type inFlightNodeClaim struct {
	podKey       client.ObjectKey
	podUID       types.UID
	nodeClaimUID types.UID
	candidate    string
	// nodePool is the Karpenter NodePool the NodeClaim was created for.
	nodePool string
}

func NewNodeExpander(
	ctx context.Context,
	allocator *gpuallocator.GpuAllocator,
	scheduler *scheduler.Scheduler,
	eventReader client.Reader,
	recorder events.EventRecorder,
) *NodeExpander {

	expander := &NodeExpander{
		client:                    allocator.Client,
		scheduler:                 scheduler,
		allocator:                 allocator,
		logger:                    log.FromContext(ctx).WithValues("component", "NodeExpander"),
		inFlightNodes:             make(map[string][]*tfv1.GPU, 10),
		failedExpansionCandidates: make(map[string]map[string]struct{}),
		failedLaunchNodePools:     make(map[string]time.Time),
		preSchedulePods:           make(map[string]*tfv1.AllocRequest, 20),
		preScheduleTimers:         make(map[string]*time.Timer, 20),
		inFlightNodeClaims:        sync.Map{},
		eventRecorder:             recorder,
		eventReader:               eventReader,
		ctx:                       ctx,
	}
	if scheduler != nil {
		expander.activatePod = func(pod *corev1.Pod) {
			scheduler.SchedulingQueue.Activate(expander.logger, map[string]*corev1.Pod{string(pod.UID): pod})
		}
	}
	allocator.RegisterBindHandler(func(req *tfv1.AllocRequest) {
		obj := &corev1.ObjectReference{
			Kind:            "Pod",
			APIVersion:      "v1",
			Namespace:       req.PodMeta.Namespace,
			Name:            req.PodMeta.Name,
			UID:             req.PodMeta.UID,
			ResourceVersion: req.PodMeta.ResourceVersion,
		}

		removed := expander.removePreSchedulePod(req.PodMeta.Namespace, req.PodMeta.Name, req.PodMeta.UID, true)
		if removed {
			// The pod a node was requested for has landed: the node no longer
			// needs the expander's shield against Karpenter. Not on the bind
			// path itself, it is a list and a few patches.
			go expander.releaseExpansionProtection(expander.ctx, req.PodMeta.UID)
			expander.clearFailedExpansionCandidates(req.PodMeta.Namespace, req.PodMeta.Name, req.PodMeta.UID)
			recorder.Eventf(obj, nil, corev1.EventTypeNormal, "NodeExpansionCheck", "Scheduled",
				"new node provisioned and pod scheduled successfully")
		}
	})

	// Start checking inFlightNodeClaims every minute to avoid stuck in inFlightNodes
	go func() {
		ticker := time.NewTicker(time.Minute)
		defer ticker.Stop()
		for {
			select {
			case <-expander.ctx.Done():
				return
			case <-ticker.C:
			}
			expander.checkInFlightNodeClaims()
			// Also covers what the bind handler cannot: deadlines, pods that
			// went away, and nodes requested before this process started.
			expander.releaseExpansionProtection(expander.ctx, "")
		}
	}()

	return expander
}

// checkInFlightNodeClaims settles the NodeClaims the expander is waiting for:
// one that has a node, or is gone, no longer counts as in flight.
func (e *NodeExpander) checkInFlightNodeClaims() {
	e.inFlightNodeClaims.Range(func(key, value any) bool {
		karpenterNodeClaim := &karpv1.NodeClaim{}
		name := key.(string)
		if err := e.client.Get(e.ctx, client.ObjectKey{Name: name}, karpenterNodeClaim); err != nil {
			if errors.IsNotFound(err) {
				e.handleTerminatedInFlightNodeClaim(name, value, e.hasInsufficientCapacityEvent(name, value))
				e.logger.Info("karpenter node claim not found, remove from inFlightNodeClaims and inFlightNodes", "nodeClaimName", name)
				return true
			}
			e.logger.Error(err, "failed to get karpenter node claim", "nodeClaimName", name)
			return true
		}
		e.cleanupInFlightNodeClaim(karpenterNodeClaim)
		return true
	})
}

// CheckInFlightNodeClaimsForTesting runs the periodic check of in-flight
// NodeClaims at once, for tests that do not wait for its ticker.
func (e *NodeExpander) CheckInFlightNodeClaimsForTesting() {
	e.checkInFlightNodeClaims()
}

func (e *NodeExpander) cleanupInFlightNodeClaim(nodeClaim *karpv1.NodeClaim) {
	if nodeClaim == nil {
		return
	}
	if nodeClaim.StatusConditions().IsTrue(status.ConditionReady) || nodeClaim.Status.NodeName != "" {
		value, _ := e.inFlightNodeClaims.Load(nodeClaim.Name)
		e.inFlightNodeClaims.Delete(nodeClaim.Name)
		e.RemoveInFlightNode(nodeClaim.Name)
		e.clearFailedExpansionCandidatesForClaim(value)
		e.logger.Info("karpenter node claim ready, remove from inFlightNodeClaims and inFlightNodes", "nodeClaimName", nodeClaim.Name)
		return
	}
	if !nodeClaim.DeletionTimestamp.IsZero() {
		value, _ := e.inFlightNodeClaims.Load(nodeClaim.Name)
		e.handleTerminatedInFlightNodeClaim(nodeClaim.Name, value, e.hasInsufficientCapacityEvent(nodeClaim.Name, value))
		e.logger.Info("karpenter node claim is deleted, remove from inFlightNodeClaims and inFlightNodes", "nodeClaimName", nodeClaim.Name)
		return
	}
	e.mu.RLock()
	_, inFlight := e.inFlightNodes[nodeClaim.Name]
	e.mu.RUnlock()
	if !inFlight {
		value, _ := e.inFlightNodeClaims.Load(nodeClaim.Name)
		e.inFlightNodeClaims.Delete(nodeClaim.Name)
		e.clearFailedExpansionCandidatesForClaim(value)
		e.logger.Info("karpenter node claim has been provisioned, remove from inFlightNodeClaims", "nodeClaimName", nodeClaim.Name)
	}
}

func (e *NodeExpander) handleTerminatedInFlightNodeClaim(name string, value any, insufficientCapacity bool) {
	e.inFlightNodeClaims.Delete(name)
	e.RemoveInFlightNode(name)

	claim, ok := value.(inFlightNodeClaim)
	if !ok {
		return
	}
	// Whatever the reason, the NodePool did not deliver a node. This does not
	// depend on finding Karpenter's InsufficientCapacityError event: an event
	// that is missed must not pin the next attempts to the same NodePool.
	e.markNodePoolLaunchFailed(claim.nodePool)
	_ = e.removePreSchedulePod(claim.podKey.Namespace, claim.podKey.Name, claim.podUID, true)

	pod := &corev1.Pod{}
	if err := e.client.Get(e.ctx, claim.podKey, pod); err != nil || pod.UID != claim.podUID {
		e.clearFailedExpansionCandidates(claim.podKey.Namespace, claim.podKey.Name, claim.podUID)
		return
	}
	roundExhausted := false
	if insufficientCapacity {
		e.addFailedExpansionCandidate(claim.podKey, claim.podUID, claim.candidate)
		roundExhausted = len(e.expansionCandidatesToTry(pod)) == 0
		if roundExhausted {
			e.eventRecorder.Eventf(pod, nil, corev1.EventTypeWarning, "NodeExpansionCandidatesExhausted", "InsufficientCapacity",
				"Karpenter NodeClaim %s failed due to insufficient capacity; all expansion candidates have failed, waiting for scheduler requeue", name)
		} else {
			e.eventRecorder.Eventf(pod, nil, corev1.EventTypeWarning, "NodeExpansionCandidateFailed", "InsufficientCapacity",
				"Karpenter NodeClaim %s failed due to insufficient capacity; trying the next expansion preference", name)
		}
	}
	if roundExhausted {
		e.logger.Info("all Karpenter expansion candidates failed, reactivating pod for a new expansion round",
			"pod", klog.KObj(pod), "nodeClaimName", name)
	}
	if e.activatePod != nil {
		e.activatePod(pod)
		e.logger.Info("reactivated pod after Karpenter NodeClaim terminated",
			"pod", klog.KObj(pod), "nodeClaimName", name, "insufficientCapacity", insufficientCapacity)
	}
}

func (e *NodeExpander) hasInsufficientCapacityEvent(name string, value any) bool {
	claim, ok := value.(inFlightNodeClaim)
	if !ok || e.eventReader == nil {
		return false
	}
	matchingFields := client.MatchingFields{
		"reason":              insufficientCapacityReason,
		"involvedObject.kind": constants.KarpenterNodeClaimKind,
	}
	if claim.nodeClaimUID != "" {
		matchingFields["involvedObject.uid"] = string(claim.nodeClaimUID)
	} else {
		matchingFields["involvedObject.name"] = name
	}
	events := &corev1.EventList{}
	if err := e.eventReader.List(e.ctx, events, matchingFields, client.Limit(1)); err != nil {
		e.logger.Error(err, "failed to list events for terminated Karpenter NodeClaim", "nodeClaimName", name)
		return false
	}
	for i := range events.Items {
		event := &events.Items[i]
		if event.InvolvedObject.Kind != constants.KarpenterNodeClaimKind {
			continue
		}
		if claim.nodeClaimUID != "" && event.InvolvedObject.UID == claim.nodeClaimUID {
			return true
		}
		if claim.nodeClaimUID == "" && event.InvolvedObject.Name == name {
			return true
		}
	}
	return false
}

func (e *NodeExpander) clearFailedExpansionCandidatesForClaim(value any) {
	claim, ok := value.(inFlightNodeClaim)
	if !ok {
		return
	}
	e.clearFailedExpansionCandidates(claim.podKey.Namespace, claim.podKey.Name, claim.podUID)
}

func (e *NodeExpander) GetNodeScalerInfo() any {
	if e == nil {
		return map[string]any{}
	}
	e.mu.RLock()
	defer e.mu.RUnlock()

	inFlightNodesCopy := make(map[string][]*tfv1.GPU, len(e.inFlightNodes))
	for nodeName, gpus := range e.inFlightNodes {
		gpuCopies := make([]*tfv1.GPU, 0, len(gpus))
		for _, gpu := range gpus {
			if gpu == nil {
				continue
			}
			gpuCopies = append(gpuCopies, gpu.DeepCopy())
		}
		inFlightNodesCopy[nodeName] = gpuCopies
	}

	preSchedulePodsCopy := make(map[string]*tfv1.AllocRequest, len(e.preSchedulePods))
	for podName, req := range e.preSchedulePods {
		if req == nil {
			continue
		}
		preSchedulePodsCopy[podName] = req.DeepCopy()
	}

	inFlightNodeClaimSnapshot := make(map[string]any)
	e.inFlightNodeClaims.Range(func(key, value any) bool {
		claim, ok := value.(inFlightNodeClaim)
		if !ok {
			inFlightNodeClaimSnapshot[key.(string)] = value
			return true
		}
		inFlightNodeClaimSnapshot[key.(string)] = map[string]string{
			"pod":       claim.podKey.String(),
			"podUID":    string(claim.podUID),
			"candidate": claim.candidate,
		}
		return true
	})
	failedExpansionCandidatesCopy := make(map[string][]string, len(e.failedExpansionCandidates))
	for podKey, candidates := range e.failedExpansionCandidates {
		values := make([]string, 0, len(candidates))
		for candidate := range candidates {
			values = append(values, candidate)
		}
		sort.Strings(values)
		failedExpansionCandidatesCopy[podKey] = values
	}
	return map[string]any{
		"inFlightNodes":             inFlightNodesCopy,
		"inFlightNodeClaims":        inFlightNodeClaimSnapshot,
		"failedExpansionCandidates": failedExpansionCandidatesCopy,
		"preSchedulePods":           preSchedulePodsCopy,
		"preScheduleTimerNum":       len(e.preScheduleTimers),
	}
}

func (e *NodeExpander) ProcessExpansion(ctx context.Context, pod *corev1.Pod) error {
	if pod == nil {
		return fmt.Errorf("pod cannot be nil")
	}
	e.mu.RLock()
	_, alreadyInPreSchedule := e.preSchedulePods[preSchedulePodKey(pod.Namespace, pod.Name)]
	inFlightCount := len(e.inFlightNodes)
	e.mu.RUnlock()

	if alreadyInPreSchedule {
		e.logger.Info("Pod already in pre-schedule state, skipping expansion check and wait for expansion", "pod", klog.KObj(pod))
		return nil
	}
	if inFlightCount >= config.GetMaxInFlightNodes() {
		e.logger.Error(nil, "Too many inFlight nodes, skipping expansion to avoid too many nodes provisioned concurrently")
		time.Sleep(WaitingInFlightNodesPeriod)
		return nil
	}

	// Step 1: Simulate scheduling without GPU plugins
	gpuNodesPassedOtherFilters, err := e.simulateSchedulingWithoutGPU(ctx, pod)
	if err != nil {
		e.eventRecorder.Eventf(pod, nil, corev1.EventTypeNormal, "NodeExpansionCheck", "DelegateToKarpenter",
			"can not schedule on any nodes even without GPU constraints, karpenter should take over expansion. error: %v", err)
		e.logger.Info("Pod schedulable but no GPU nodes available, karpenter should take over expansion",
			"namespace", pod.Namespace, "pod", pod.Name, "error", err)
		return nil
	}
	if len(gpuNodesPassedOtherFilters) == 0 {
		e.eventRecorder.Eventf(pod, nil, corev1.EventTypeNormal, "NodeExpansionCheck", "DelegateToKarpenter",
			"can not schedule on any nodes even without GPU constraints, karpenter should take over expansion, 0 fit nodes")
		e.logger.Info("Pod schedulable but no GPU nodes available, karpenter should take over expansion",
			"namespace", pod.Namespace, "pod", pod.Name)
		return nil
	}

	// Step 2: Check if it's a GPU resource issue, include inFlightNodes
	nodeGPUs := e.allocator.GetNodeGpuStore()
	allGpus := []*tfv1.GPU{}
	// Shuffle gpuNodes to avoid always using the same node in the same region
	mutable.Shuffle(gpuNodesPassedOtherFilters)
	for _, gpuNode := range gpuNodesPassedOtherFilters {
		if gpus, ok := nodeGPUs[gpuNode.Name]; ok {
			for _, gpu := range gpus {
				allGpus = append(allGpus, gpu)
			}
		}
	}
	e.mu.RLock()
	inFlightGPUSnapshot := make(map[string]*tfv1.GPU, len(e.inFlightNodes)*4)
	for _, inFlightGPUs := range e.inFlightNodes {
		for _, gpu := range inFlightGPUs {
			if gpu == nil {
				continue
			}
			snapshot := gpu.DeepCopy()
			inFlightGPUSnapshot[gpu.Name] = snapshot
			allGpus = append(allGpus, snapshot)
		}
	}
	e.mu.RUnlock()
	if len(allGpus) == 0 {
		e.eventRecorder.Eventf(pod, nil, corev1.EventTypeWarning, "NodeExpansionCheck", "NoGPUNodes",
			"all schedulable nodes are none GPU nodes, manual check required")
		e.logger.Info("No GPU nodes can put the Pod, manual check required", "namespace", pod.Namespace, "pod", pod.Name)
		return nil
	}

	// Step 3: Check if it's a GPU resource issue, include inFlightNodes
	allocRequest, satisfied, isResourceIssue, onlyCanBeFlightGPU := e.checkGPUFitWithInflightNodes(pod, allGpus, inFlightGPUSnapshot)
	if satisfied {
		if onlyCanBeFlightGPU {
			e.addPreSchedulePod(allocRequest)
			// Pod should be scheduled after new node is provisioned
			e.eventRecorder.Eventf(pod, nil, corev1.EventTypeNormal, "NodeExpansionCheck", "PreScheduled",
				"fit in-flight GPU resources, pod should be scheduled after new node is provisioned")
		} else {
			// GPU free-up during expansion, or satisfied by in-flight nodes, pod can be scheduled now or a while later
			e.eventRecorder.Eventf(pod, nil, corev1.EventTypeNormal, "NodeExpansionCheck", "Schedulable",
				"fit GPU resources, pod should be scheduled now or a while later on existing/provisioning nodes")
		}
		return nil
	}
	if !isResourceIssue {
		e.eventRecorder.Eventf(pod, nil, corev1.EventTypeWarning, "NodeExpansionCheck", "NonGPUIssue",
			"pod scheduling failure not due to GPU resources, manual check required")
		e.logger.Info("Pod scheduling failure not due to GPU resources, manual check required",
			"namespace", pod.Namespace, "pod", pod.Name)
		return nil
	}

	// Step 4: Caused by insufficient GPU resources, try find node until it satisfies the pod
	preScheduled := false
	for _, gpuNode := range e.orderExpansionTemplates(gpuNodesPassedOtherFilters) {
		// when node is not owned by any known provisioner, skip check, until find a node can be expanded
		if len(gpuNode.OwnerReferences) == 0 {
			continue
		}
		preparedNode, preparedGPUs := e.prepareNewNodesForScheduleAttempt(gpuNode, nodeGPUs[gpuNode.Name])
		if !e.checkGPUFitForNewNode(pod, preparedGPUs) {
			continue
		}

		e.logger.Info("prepare new node for schedule attempt from existing node", "existingNode", gpuNode.Name, "newNode", preparedNode.Name)
		err = e.createGPUNodeClaim(ctx, pod, preparedNode)
		if err != nil {
			return err
		}

		e.addInFlightNode(preparedNode, preparedGPUs)
		e.addPreSchedulePod(allocRequest)
		preScheduled = true
		break
	}
	if !preScheduled {
		e.eventRecorder.Eventf(pod, nil, corev1.EventTypeWarning, "NodeExpansionFailed", "Failed",
			"failed to satisfy the pending pod, no potential GPU nodes can fit")
		return fmt.Errorf("failed to satisfy the pending pod, no potential GPU nodes can fit")
	}
	return nil
}

// orderExpansionTemplates returns the nodes in the order they are tried as the
// template of a new node. The template decides which provisioner, and with
// Karpenter which NodePool, the new node is requested from; within a NodePool
// Karpenter itself picks reserved capacity first, see
// createKarpenterNodeClaimDirect.
//
// Nodes on reserved capacity come first, so that a NodePool with reserved
// capacity is asked before one that is billed by the hour. Nodes of a NodePool
// whose last NodeClaim did not become a node come last, which is what moves
// the Pod on to the next NodePool when the reservations are full: a preferred
// NodePool that cannot launch must not keep the Pod from the others. Among
// NodePools that all failed, the one whose failure is oldest is tried first, so
// the attempts rotate. The input is shuffled; nodes that rank the same keep
// that order.
func (e *NodeExpander) orderExpansionTemplates(nodes []*corev1.Node) []*corev1.Node {
	preferReserved := e.allocator == nil || e.allocator.PreferReservedCapacity()
	now := time.Now()

	e.mu.Lock()
	for nodePool, failedAt := range e.failedLaunchNodePools {
		if now.Sub(failedAt) >= nodePoolLaunchBackoff {
			delete(e.failedLaunchNodePools, nodePool)
		}
	}
	failed := make(map[string]time.Time, len(e.failedLaunchNodePools))
	for nodePool, failedAt := range e.failedLaunchNodePools {
		failed[nodePool] = failedAt
	}
	e.mu.Unlock()

	failedAt := func(node *corev1.Node) (time.Time, bool) {
		at, ok := failed[node.Labels[karpv1.NodePoolLabelKey]]
		return at, ok
	}
	rank := func(node *corev1.Node) int {
		if _, ok := failedAt(node); ok {
			return 2
		}
		if preferReserved && utils.IsReservedCapacityNode(node.Labels) {
			return 0
		}
		return 1
	}
	ordered := append([]*corev1.Node(nil), nodes...)
	sort.SliceStable(ordered, func(i, j int) bool {
		ri, rj := rank(ordered[i]), rank(ordered[j])
		if ri != rj {
			return ri < rj
		}
		if ri == 2 {
			ati, _ := failedAt(ordered[i])
			atj, _ := failedAt(ordered[j])
			return ati.Before(atj)
		}
		return false
	})
	return ordered
}

func (e *NodeExpander) markNodePoolLaunchFailed(nodePool string) {
	if nodePool == "" {
		return
	}
	e.mu.Lock()
	if e.failedLaunchNodePools == nil {
		e.failedLaunchNodePools = make(map[string]time.Time)
	}
	e.failedLaunchNodePools[nodePool] = time.Now()
	e.mu.Unlock()
}

// isResolvedReservationRequirement reports whether a requirement of a
// Karpenter NodeClaim names the capacity reservation Karpenter resolved for
// that one node, and not a choice of the NodePool or of a Pod.
//
// When Karpenter schedules a NodeClaim into reserved capacity it narrows the
// claim to karpenter.sh/capacity-type In [reserved] and to the IDs of the
// reservations it counted on (for AWS karpenter.k8s.aws/capacity-reservation-id,
// next to capacity-reservation-type). A new NodeClaim that copied them could
// only be launched into those very reservations: with a NodePool that also
// allows on-demand it falls back to on-demand as soon as they are full, even
// though another reservation of the NodePool has room.
//
// isReservedCapacityNarrowing is the first of the two, isResolvedReservationRequirement
// covers both.
func isReservedCapacityNarrowing(requirement karpv1.NodeSelectorRequirementWithMinValues) bool {
	return requirement.Key == karpv1.CapacityTypeLabelKey &&
		requirement.Operator == corev1.NodeSelectorOpIn &&
		len(requirement.Values) == 1 && requirement.Values[0] == karpv1.CapacityTypeReserved
}

func isResolvedReservationRequirement(requirement karpv1.NodeSelectorRequirementWithMinValues) bool {
	if requirement.Key == karpv1.CapacityTypeLabelKey {
		return isReservedCapacityNarrowing(requirement)
	}
	return isCapacityReservationKey(requirement.Key)
}

// isCapacityReservationKey reports whether a label key describes the capacity
// reservation of a node, such as karpenter.k8s.aws/capacity-reservation-id.
func isCapacityReservationKey(key string) bool {
	if _, name, found := strings.Cut(key, "/"); found {
		return strings.HasPrefix(name, "capacity-reservation-")
	}
	return false
}

func expansionPodKey(namespace, name string, uid types.UID) string {
	return expansionPodPrefix(namespace, name) + string(uid)
}

func expansionPodPrefix(namespace, name string) string {
	return namespace + "/" + name + "/"
}

func (e *NodeExpander) addFailedExpansionCandidate(podKey client.ObjectKey, podUID types.UID, candidate string) {
	if candidate == "" {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	key := expansionPodKey(podKey.Namespace, podKey.Name, podUID)
	if e.failedExpansionCandidates[key] == nil {
		e.failedExpansionCandidates[key] = make(map[string]struct{})
	}
	e.failedExpansionCandidates[key][candidate] = struct{}{}
}

func (e *NodeExpander) clearFailedExpansionCandidates(namespace, name string, uid types.UID) {
	e.mu.Lock()
	delete(e.failedExpansionCandidates, expansionPodKey(namespace, name, uid))
	e.mu.Unlock()
}

// ClearFailedExpansionCandidatesForPod removes all candidate history for a
// deleted Pod, including entries left by an older UID with the same name.
func (e *NodeExpander) ClearFailedExpansionCandidatesForPod(namespace, name string) {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	prefix := expansionPodPrefix(namespace, name)
	for key := range e.failedExpansionCandidates {
		if strings.HasPrefix(key, prefix) {
			delete(e.failedExpansionCandidates, key)
		}
	}
}

const relaxedExpansionCandidate = "<relaxed>"

type expansionCandidate struct {
	candidate    string
	requirements map[string][]string
	// extra holds the Pod's other required constraints: keys outside the
	// instance type / zone / region set, and operators other than In. The
	// NodeClaim is no longer a copy of the template node, so without them
	// Karpenter can launch a node the Pod does not match.
	extra []corev1.NodeSelectorRequirement
}

// extraExpansionRequirements returns the expressions that the candidate
// requirements do not carry. Keys Karpenter does not accept in NodeClaim
// requirements, such as kubernetes.io/hostname, are skipped.
func extraExpansionRequirements(expressions []corev1.NodeSelectorRequirement) []corev1.NodeSelectorRequirement {
	var extra []corev1.NodeSelectorRequirement
	for _, expression := range expressions {
		if expression.Operator == corev1.NodeSelectorOpIn && isExpansionRequirementKey(expression.Key) {
			continue
		}
		if karpv1.IsRestrictedLabel(expression.Key) != nil {
			continue
		}
		extra = append(extra, *expression.DeepCopy())
	}
	return extra
}

// customLabelsFromRequirements resolves a value for each custom label key in
// the requirements, as Karpenter's resolveCustomLabelsFromRequirements does.
// Karpenter only does that for NodeClaims it creates itself; the Node of a
// NodeClaim created here gets the NodeClaim's metadata labels plus what the
// cloud provider resolves for well-known keys, so a custom requirement such as
// servicegroup In [ai-gpu] would otherwise never become a Node label.
func customLabelsFromRequirements(requirements []karpv1.NodeSelectorRequirementWithMinValues) map[string]string {
	type keyState struct {
		in, notIn    []string
		hasIn        bool
		exists, none bool
	}
	states := make(map[string]*keyState)
	for _, requirement := range requirements {
		key := requirement.Key
		if karpv1.WellKnownLabels.Has(key) || karpv1.RestrictedLabels.Has(key) || karpv1.IsRestrictedLabel(key) != nil {
			continue
		}
		state := states[key]
		if state == nil {
			state = &keyState{}
			states[key] = state
		}
		switch requirement.Operator {
		case corev1.NodeSelectorOpIn:
			if state.hasIn {
				state.in = lo.Intersect(state.in, requirement.Values)
			} else {
				state.in, state.hasIn = append([]string(nil), requirement.Values...), true
			}
		case corev1.NodeSelectorOpNotIn:
			state.notIn = append(state.notIn, requirement.Values...)
		case corev1.NodeSelectorOpExists:
			state.exists = true
		case corev1.NodeSelectorOpDoesNotExist:
			state.none = true
		}
	}
	labels := make(map[string]string, len(states))
	for key, state := range states {
		if state.none {
			continue
		}
		if state.hasIn {
			values := lo.Without(state.in, state.notIn...)
			if len(values) > 0 {
				sort.Strings(values)
				labels[key] = values[0]
			}
			continue
		}
		if state.exists {
			// ponytail: any value satisfies Exists; Karpenter picks a random
			// number, "true" reads better. A NotIn on the same key is ignored.
			labels[key] = constants.TrueStringValue
		}
	}
	return labels
}

func extraRequirementsKey(extra []corev1.NodeSelectorRequirement) string {
	parts := make([]string, 0, len(extra))
	for _, expression := range extra {
		values := append([]string(nil), expression.Values...)
		sort.Strings(values)
		parts = append(parts, expression.Key+" "+string(expression.Operator)+" "+strings.Join(values, ","))
	}
	sort.Strings(parts)
	return strings.Join(parts, ";")
}

// mergeExtraKarpenterRequirements adds the Pod's extra constraints to the
// NodeClaim. In expressions are intersected with what is already there and
// reject the candidate when nothing is left; other operators are appended and
// Karpenter intersects them.
func mergeExtraKarpenterRequirements(spec *karpv1.NodeClaimSpec, extra []corev1.NodeSelectorRequirement) bool {
	in := make(map[string][]string)
	for _, expression := range extra {
		if expression.Operator != corev1.NodeSelectorOpIn {
			continue
		}
		merged, compatible := mergeExpansionRequirementValues(in, map[string][]string{expression.Key: expression.Values})
		if !compatible {
			return false
		}
		in = merged
	}
	if !mergeKarpenterRequirements(spec, in) {
		return false
	}
	for _, expression := range extra {
		if expression.Operator == corev1.NodeSelectorOpIn {
			continue
		}
		requirement := karpv1.NodeSelectorRequirementWithMinValues{NodeSelectorRequirement: expression}
		if !slices.ContainsFunc(spec.Requirements, func(r karpv1.NodeSelectorRequirementWithMinValues) bool {
			return r.Key == requirement.Key && r.Operator == requirement.Operator &&
				slices.Equal(r.Values, requirement.Values) && r.MinValues == nil
		}) {
			spec.Requirements = append(spec.Requirements, requirement)
		}
	}
	return true
}

func preferredExpansionCandidates(pod *corev1.Pod) []expansionCandidate {
	if pod == nil || pod.Spec.Affinity == nil || pod.Spec.Affinity.NodeAffinity == nil {
		return []expansionCandidate{{candidate: relaxedExpansionCandidate}}
	}
	terms := append([]corev1.PreferredSchedulingTerm(nil),
		pod.Spec.Affinity.NodeAffinity.PreferredDuringSchedulingIgnoredDuringExecution...)
	sort.SliceStable(terms, func(i, j int) bool {
		return terms[i].Weight > terms[j].Weight
	})

	candidates := make([]expansionCandidate, 0, len(terms)+1)
	seen := make(map[string]struct{}, len(terms)+1)
	for _, term := range terms {
		requirements := make(map[string][]string)
		for _, expression := range term.Preference.MatchExpressions {
			if expression.Operator != corev1.NodeSelectorOpIn ||
				!isExpansionRequirementKey(expression.Key) {
				continue
			}
			requirements[expression.Key] = append([]string(nil), expression.Values...)
		}
		candidate := expansionRequirementsKey(requirements)
		if candidate == "" {
			continue
		}
		if _, exists := seen[candidate]; exists {
			continue
		}
		seen[candidate] = struct{}{}
		candidates = append(candidates, expansionCandidate{candidate: candidate, requirements: requirements})
	}
	candidates = append(candidates, expansionCandidate{candidate: relaxedExpansionCandidate})
	return candidates
}

func requiredExpansionCandidates(pod *corev1.Pod) []expansionCandidate {
	if pod == nil || pod.Spec.Affinity == nil || pod.Spec.Affinity.NodeAffinity == nil ||
		pod.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution == nil {
		return []expansionCandidate{{}}
	}
	terms := pod.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution.NodeSelectorTerms
	if len(terms) == 0 {
		return []expansionCandidate{{}}
	}

	candidates := make([]expansionCandidate, 0, len(terms))
	seen := make(map[string]struct{}, len(terms))
	for _, term := range terms {
		requirements := make(map[string][]string)
		compatible := true
		for _, expression := range term.MatchExpressions {
			if expression.Operator != corev1.NodeSelectorOpIn || !isExpansionRequirementKey(expression.Key) {
				continue
			}
			var merged map[string][]string
			merged, compatible = mergeExpansionRequirementValues(requirements, map[string][]string{
				expression.Key: expression.Values,
			})
			if !compatible {
				break
			}
			requirements = merged
		}
		if !compatible {
			continue
		}
		extra := extraExpansionRequirements(term.MatchExpressions)
		candidate := expansionRequirementsKey(requirements)
		if extraKey := extraRequirementsKey(extra); extraKey != "" {
			candidate += "|" + extraKey
		}
		if _, exists := seen[candidate]; exists {
			continue
		}
		seen[candidate] = struct{}{}
		candidates = append(candidates, expansionCandidate{candidate: candidate, requirements: requirements, extra: extra})
	}
	return candidates
}

// podNodeSelectorExtraRequirements returns the nodeSelector entries that
// podKarpenterRequirementValues does not carry.
func podNodeSelectorExtraRequirements(pod *corev1.Pod) []corev1.NodeSelectorRequirement {
	if pod == nil {
		return nil
	}
	expressions := make([]corev1.NodeSelectorRequirement, 0, len(pod.Spec.NodeSelector))
	for key, value := range pod.Spec.NodeSelector {
		if isExpansionRequirementKey(key) {
			continue
		}
		expressions = append(expressions, corev1.NodeSelectorRequirement{
			Key: key, Operator: corev1.NodeSelectorOpIn, Values: []string{value},
		})
	}
	return extraExpansionRequirements(expressions)
}

func podExpansionCandidates(pod *corev1.Pod) []expansionCandidate {
	baseRequirements := podKarpenterRequirementValues(pod)
	baseExtra := podNodeSelectorExtraRequirements(pod)
	requiredCandidates := requiredExpansionCandidates(pod)
	preferredCandidates := preferredExpansionCandidates(pod)
	candidates := make([]expansionCandidate, 0, len(requiredCandidates)*len(preferredCandidates))
	seen := make(map[string]struct{}, cap(candidates))

	// Preserve preferred weight order, then try required OR terms in their
	// declaration order for each preference.
	for _, preferred := range preferredCandidates {
		for _, required := range requiredCandidates {
			requirements, compatible := mergeExpansionRequirementValues(
				baseRequirements, required.requirements, preferred.requirements,
			)
			if !compatible {
				continue
			}
			extra := append(append([]corev1.NodeSelectorRequirement(nil), baseExtra...), required.extra...)
			candidate := expansionRequirementsKey(requirements)
			if candidate == "" {
				candidate = relaxedExpansionCandidate
			}
			if extraKey := extraRequirementsKey(extra); extraKey != "" {
				candidate += "|" + extraKey
			}
			if _, exists := seen[candidate]; exists {
				continue
			}
			seen[candidate] = struct{}{}
			candidates = append(candidates, expansionCandidate{candidate: candidate, requirements: requirements, extra: extra})
		}
	}
	return candidates
}

func mergeExpansionRequirementValues(requirementSets ...map[string][]string) (map[string][]string, bool) {
	merged := make(map[string][]string)
	for _, requirements := range requirementSets {
		for key, values := range requirements {
			values = uniqueStrings(values)
			if len(values) == 0 {
				return nil, false
			}
			current, exists := merged[key]
			if !exists {
				merged[key] = append([]string(nil), values...)
				continue
			}
			allowed := make(map[string]struct{}, len(values))
			for _, value := range values {
				allowed[value] = struct{}{}
			}
			intersection := make([]string, 0, len(current))
			for _, value := range current {
				if _, ok := allowed[value]; ok {
					intersection = append(intersection, value)
				}
			}
			if len(intersection) == 0 {
				return nil, false
			}
			merged[key] = intersection
		}
	}
	return merged, true
}

func isExpansionRequirementKey(key string) bool {
	return key == corev1.LabelInstanceTypeStable ||
		key == corev1.LabelTopologyZone ||
		key == corev1.LabelTopologyRegion
}

func expansionRequirementsKey(requirements map[string][]string) string {
	keys := []string{corev1.LabelInstanceTypeStable, corev1.LabelTopologyZone, corev1.LabelTopologyRegion}
	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		values := append([]string(nil), requirements[key]...)
		if len(values) == 0 {
			continue
		}
		sort.Strings(values)
		parts = append(parts, key+"="+strings.Join(values, ","))
	}
	return strings.Join(parts, ";")
}

func (e *NodeExpander) expansionCandidatesToTry(pod *corev1.Pod) []expansionCandidate {
	candidates := podExpansionCandidates(pod)
	podKey := expansionPodKey(pod.Namespace, pod.Name, pod.UID)
	prefix := expansionPodPrefix(pod.Namespace, pod.Name)

	e.mu.Lock()
	defer e.mu.Unlock()
	// A recreated Pod starts a new expansion attempt. Drop candidate history
	// from older UIDs while preserving the current Pod's failures.
	for key := range e.failedExpansionCandidates {
		if strings.HasPrefix(key, prefix) && key != podKey {
			delete(e.failedExpansionCandidates, key)
		}
	}
	failed := e.failedExpansionCandidates[podKey]
	remaining := make([]expansionCandidate, 0, len(candidates))
	for _, candidate := range candidates {
		if _, exists := failed[candidate.candidate]; !exists {
			remaining = append(remaining, candidate)
		}
	}
	return remaining
}

// resetExpansionCandidatesForNewRound clears a fully exhausted candidate set.
// It is called after the scheduler requeues and rejects the Pod again, so a
// failed expansion round does not immediately restart itself.
func (e *NodeExpander) resetExpansionCandidatesForNewRound(pod *corev1.Pod) bool {
	if e == nil || pod == nil {
		return false
	}
	candidates := podExpansionCandidates(pod)
	if len(candidates) == 0 {
		return false
	}

	podKey := expansionPodKey(pod.Namespace, pod.Name, pod.UID)
	e.mu.Lock()
	defer e.mu.Unlock()
	failed, exists := e.failedExpansionCandidates[podKey]
	if !exists {
		return false
	}
	for _, candidate := range candidates {
		if _, exists := failed[candidate.candidate]; !exists {
			return false
		}
	}
	delete(e.failedExpansionCandidates, podKey)
	return true
}

func (e *NodeExpander) addInFlightNode(node *corev1.Node, gpus []*tfv1.GPU) {
	e.mu.Lock()
	e.inFlightNodes[node.Name] = gpus
	e.mu.Unlock()
}

func (e *NodeExpander) addPreSchedulePod(allocRequest *tfv1.AllocRequest) {
	e.mu.Lock()
	defer e.mu.Unlock()
	podMeta := allocRequest.PodMeta
	key := preSchedulePodKey(podMeta.Namespace, podMeta.Name)
	if oldTimer, ok := e.preScheduleTimers[key]; ok {
		oldTimer.Stop()
	}
	e.preSchedulePods[key] = allocRequest
	// Add timer for each pre-scheduled pod, if not scheduled for 10 minutes, make warning event and remove from mem
	timer := time.AfterFunc((10 * time.Minute), func() {
		currentPod := &corev1.Pod{}
		err := e.client.Get(e.ctx, client.ObjectKey{Name: podMeta.Name, Namespace: podMeta.Namespace}, currentPod)
		if err != nil {
			if errors.IsNotFound(err) {
				_ = e.removePreSchedulePod(podMeta.Namespace, podMeta.Name, podMeta.UID, false)
				e.clearFailedExpansionCandidates(podMeta.Namespace, podMeta.Name, podMeta.UID)
			}
			e.logger.Error(err, "failed to get pod for node expansion check",
				"namespace", podMeta.Namespace, "pod", podMeta.Name)
			_ = e.removePreSchedulePod(podMeta.Namespace, podMeta.Name, podMeta.UID, false)
			return
		}
		// A replacement Pod may reuse the same namespace/name while this old
		// timer is still firing. Never let the old UID touch the new Pod's state.
		if currentPod.UID != podMeta.UID {
			return
		}
		if !currentPod.DeletionTimestamp.IsZero() {
			_ = e.removePreSchedulePod(podMeta.Namespace, podMeta.Name, podMeta.UID, false)
			e.clearFailedExpansionCandidates(podMeta.Namespace, podMeta.Name, podMeta.UID)
			return
		}
		if currentPod.Spec.NodeName != "" {
			// already scheduled, remove pre-scheduled pod
			e.eventRecorder.Eventf(currentPod, nil, corev1.EventTypeNormal, "NodeExpansionCheck", "Scheduled",
				"new node provisioned and pod scheduled successfully")
			e.logger.Info("new node provisioned and pod scheduled successfully",
				"namespace", podMeta.Namespace, "pod", podMeta.Name)
			_ = e.removePreSchedulePod(podMeta.Namespace, podMeta.Name, podMeta.UID, false)
			e.clearFailedExpansionCandidates(podMeta.Namespace, podMeta.Name, podMeta.UID)
		} else {
			// not scheduled, record warning event and remove pre-scheduled pod
			e.eventRecorder.Eventf(currentPod, nil, corev1.EventTypeWarning, "NodeExpansionCheck", "ScheduleTimeout",
				"failed to schedule pod after 10 minutes")
			e.logger.Info("failed to schedule pod after 10 minutes",
				"namespace", podMeta.Namespace, "pod", podMeta.Name)
			_ = e.removePreSchedulePod(podMeta.Namespace, podMeta.Name, podMeta.UID, false)
		}
	})
	e.preScheduleTimers[key] = timer
}

func (e *NodeExpander) RemoveInFlightNode(nodeName string) {
	if e == nil {
		return
	}
	e.mu.Lock()
	if _, ok := e.inFlightNodes[nodeName]; ok {
		delete(e.inFlightNodes, nodeName)
		e.logger.Info("Removed in-flight node", "node", nodeName, "remaining inflight nodes", len(e.inFlightNodes))
	}
	e.mu.Unlock()
}

func preSchedulePodKey(namespace, name string) string {
	return namespace + "/" + name
}

func (e *NodeExpander) removePreSchedulePod(namespace, podName string, podUID types.UID, stopTimer bool) bool {
	if e == nil {
		return false
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	key := preSchedulePodKey(namespace, podName)
	if alloc, ok := e.preSchedulePods[key]; ok && podUID != "" && alloc != nil && alloc.PodMeta.UID != podUID {
		return false
	}
	if stopTimer {
		if timer, ok := e.preScheduleTimers[key]; ok {
			timer.Stop()
		}
	}
	delete(e.preScheduleTimers, key)

	if _, ok := e.preSchedulePods[key]; ok {
		delete(e.preSchedulePods, key)
		e.logger.Info("Removed pre-scheduled pod", "namespace", namespace, "pod", podName, "remaining pre-scheduled pods", len(e.preSchedulePods))
		return true
	}
	return false
}

// RemovePreSchedulePod removes a pre-scheduled pod identified by namespace/name.
func (e *NodeExpander) RemovePreSchedulePod(namespace, podName string, stopTimer bool) bool {
	return e.removePreSchedulePod(namespace, podName, "", stopTimer)
}

func (e *NodeExpander) prepareNewNodesForScheduleAttempt(
	templateNode *corev1.Node, templateGPUs map[string]*tfv1.GPU,
) (*corev1.Node, []*tfv1.GPU) {
	newPreparedNode := templateNode.DeepCopy()
	newPreparedNode.Name = constants.TensorFusionSystemName + "-" + rand.String(10)
	if newPreparedNode.Labels != nil {
		newPreparedNode.Labels[constants.KubernetesHostNameLabel] = newPreparedNode.Name
	}
	newPreparedGPUs := make([]*tfv1.GPU, 0, len(templateGPUs))
	for _, gpu := range templateGPUs {
		gpuCopy := gpu.DeepCopy()
		gpuCopy.Name = "gpu-" + rand.String(12)
		// The copy stands for a GPU of a node that does not exist yet: it is
		// idle, healthy and not taken by a native device plugin, whatever the
		// template GPU is. Copying the template's usedBy, phase or partitions
		// made PhaseFilter or SharedWholeGPUFilter reject every copy of a node
		// whose GPUs native Pods hold, so expansion found no node that could fit.
		gpuCopy.Status.Available = gpuCopy.Status.Capacity.DeepCopy()
		gpuCopy.Status.UsedBy = tfv1.UsedByTensorFusion
		gpuCopy.Status.Phase = tfv1.TensorFusionGPUPhaseRunning
		gpuCopy.Status.RunningApps = nil
		gpuCopy.Status.AllocatedPartitions = nil
		gpuCopy.Status.IsolationPolicy = e.allocator.IsolationPolicy()
		gpuCopy.Status.ActiveIsolationMode = ""
		gpuCopy.Status.DynamicIsolationConflict = false
		if gpuCopy.Status.NodeSelector == nil {
			gpuCopy.Status.NodeSelector = make(map[string]string, 1)
		}
		gpuCopy.Status.NodeSelector[constants.KubernetesHostNameLabel] = newPreparedNode.Name
		newPreparedGPUs = append(newPreparedGPUs, gpuCopy)
	}
	return newPreparedNode, newPreparedGPUs
}

func (e *NodeExpander) simulateSchedulingWithoutGPU(ctx context.Context, pod *corev1.Pod) ([]*corev1.Node, error) {
	state := framework.NewCycleState()
	state.SetRecordPluginMetrics(false)
	podsToActivate := framework.NewPodsToActivate()
	state.Write(framework.PodsToActivateKey, podsToActivate)
	state.Write(fwk.StateKey(constants.SchedulerSimulationKey), &gpuallocator.SimulateSchedulingFilterDetail{
		FilterStageDetails: []filter.FilterDetail{},
	})

	// simulate schedulingCycle non side effect part
	fwkInstance := e.scheduler.Profiles[pod.Spec.SchedulerName]
	if fwkInstance == nil {
		log.FromContext(ctx).Error(nil, "scheduler framework not found", "pod", pod.Name, "namespace", pod.Namespace)
		return nil, fmt.Errorf("scheduler framework not found")
	}
	if pod.Labels == nil {
		return nil, fmt.Errorf("pod labels is nil, pod: %s", pod.Name)
	}

	// Disable the tensor fusion component label to simulate scheduling without GPU plugins
	// NOTE: must apply patch after `go mod vendor`, FindNodesThatFitPod is not exported from Kubernetes
	// Run `git apply ./patches/scheduler-sched-one.patch` once or `bash scripts/patch-scheduler.sh`
	if !utils.IsTensorFusionPod(pod) {
		return nil, fmt.Errorf("pod to check expansion is not a tensor fusion worker pod: %s", pod.Name)
	}
	if err := e.scheduler.UpdateNodeInfoSnapshot(ctx); err != nil {
		return nil, fmt.Errorf("refresh scheduler snapshot before expansion simulation: %w", err)
	}
	delete(pod.Labels, constants.LabelComponent)
	scheduleResult, _, _, err := e.scheduler.FindNodesThatFitPod(ctx, fwkInstance, state, &framework.QueuedPodInfo{PodInfo: &framework.PodInfo{Pod: pod}})
	pod.Labels[constants.LabelComponent] = constants.ComponentWorker
	if len(scheduleResult) == 0 {
		return nil, err
	}
	result := []*corev1.Node{}
	for _, nodeInfo := range scheduleResult {
		result = append(result, nodeInfo.Node())
	}
	return result, nil
}

func (e *NodeExpander) checkGPUFitWithInflightNodes(pod *corev1.Pod, potentialGpus []*tfv1.GPU, inflightSnapshot map[string]*tfv1.GPU) (
	allocRequest *tfv1.AllocRequest,
	satisfied bool,
	isResourceIssue bool,
	onlyCanBeFlightGPU bool,
) {
	// NOTE: a known issue, if cpu/mem not enough or affinity not satisfied for pre-scheduled pods inside inFlightNodes,
	// it will not be considered, when inflight created and the Pod still not be able to schedule on new node,
	// wait next scheduling check and node expansion period (k8s move UnscheduleQueue to ActiveQueue every 5 minutes)
	e.mu.RLock()
	preScheduleSnapshot := make([]*tfv1.AllocRequest, 0, len(e.preSchedulePods))
	for _, alloc := range e.preSchedulePods {
		if alloc != nil {
			preScheduleSnapshot = append(preScheduleSnapshot, alloc.DeepCopy())
		}
	}
	e.mu.RUnlock()

	for _, alloc := range preScheduleSnapshot {
		preScheduledPodPreAllocated := applyPreScheduledAllocationToInflightGPUs(e.allocator, alloc, inflightSnapshot)
		// this is unexpected, all pre-scheduled pod should be able to place into inFlight node
		// possible happen when new node added to cluster and removed from inFlight nodes, simultaneously,
		// new Pods added and also unschedulable, trigger node expansion before previous Pod scheduled
		if !preScheduledPodPreAllocated {
			e.logger.Info("[Warning] pre-scheduled pod can not set into InFlight node anymore, remove queue and retry later",
				"pod", alloc.PodMeta.Name, "namespace", alloc.PodMeta.Namespace)
			_ = e.removePreSchedulePod(alloc.PodMeta.Namespace, alloc.PodMeta.Name, alloc.PodMeta.UID, true)
		}
	}

	// Get allocation request
	allocRequest, _, err := utils.ComposeAllocationRequest(e.ctx, pod)
	if err != nil {
		return nil, false, true, false
	}

	quotaStore := e.allocator.GetQuotaStore()
	if err := quotaStore.CheckSingleQuotaAvailable(allocRequest); err != nil {
		e.logger.Error(err, "can not schedule pod due to single workload quotas issue")
		return allocRequest, false, false, false
	}

	// Check total quota with pre-scheduled pods
	toScheduleResource := &tfv1.GPUResourceUsage{
		Requests: tfv1.Resource{
			Tflops: resource.Quantity{},
			Vram:   resource.Quantity{},
		},
		Limits: tfv1.Resource{
			Tflops: resource.Quantity{},
			Vram:   resource.Quantity{},
		},
		Workers: int32(len(preScheduleSnapshot)),
	}
	for _, alloc := range preScheduleSnapshot {
		toScheduleResource.Requests.Tflops.Add(alloc.Request.Tflops)
		toScheduleResource.Requests.Vram.Add(alloc.Request.Vram)
		toScheduleResource.Limits.Tflops.Add(alloc.Limit.Tflops)
		toScheduleResource.Limits.Vram.Add(alloc.Limit.Vram)
	}
	if err := quotaStore.CheckTotalQuotaWithPreScheduled(allocRequest, toScheduleResource); err != nil {
		e.logger.Error(err, "can not schedule pod due to namespace level quotas issue")
		return allocRequest, false, false, false
	}

	// Check if existing + inflight nodes can satisfy the request
	filteredGPUs, _, err := e.allocator.Filter(allocRequest, potentialGpus, false)
	if err != nil || len(filteredGPUs) == 0 {
		return allocRequest, false, true, false
	}

	onlyCanBeFlightGPU = true
	for _, gpu := range filteredGPUs {
		if _, ok := inflightSnapshot[gpu.Name]; !ok {
			onlyCanBeFlightGPU = false
			break
		}
	}
	return allocRequest, true, false, onlyCanBeFlightGPU
}

func applyPreScheduledAllocationToInflightGPUs(
	allocator *gpuallocator.GpuAllocator,
	alloc *tfv1.AllocRequest,
	inflight map[string]*tfv1.GPU,
) bool {
	if allocator == nil || alloc == nil {
		return false
	}
	working := make(map[string]*tfv1.GPU, len(inflight))
	for name, gpu := range inflight {
		if gpu != nil {
			working[name] = gpu.DeepCopy()
		}
	}

	remaining := int(alloc.Count)
	if remaining < 1 {
		remaining = 1
	}
	for _, gpu := range working {
		if remaining == 0 {
			break
		}
		if gpu.Status.Capacity == nil || gpu.Status.Available == nil ||
			!allocator.IsGPUIsolationCompatible(gpu, alloc.Isolation) {
			continue
		}

		if alloc.Isolation == tfv1.IsolationModeShared {
			if len(gpu.Status.AllocatedPartitions) > 0 ||
				gpu.Status.Available.Tflops.Cmp(gpu.Status.Capacity.Tflops) != 0 ||
				gpu.Status.Available.Vram.Cmp(gpu.Status.Capacity.Vram) != 0 {
				continue
			}
			gpu.Status.Available.Tflops = resource.Quantity{}
			gpu.Status.Available.Vram = resource.Quantity{}
		} else {
			reqTflops := alloc.Request.Tflops
			if !alloc.Request.ComputePercent.IsZero() {
				reqTflops = *utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, alloc.Request)
			}
			if gpu.Status.Available.Tflops.Cmp(reqTflops) < 0 ||
				gpu.Status.Available.Vram.Cmp(alloc.Request.Vram) < 0 {
				continue
			}
			gpu.Status.Available.Tflops.Sub(reqTflops)
			gpu.Status.Available.Vram.Sub(alloc.Request.Vram)
		}
		if allocator.IsolationPolicy() == tfv1.IsolationModePolicyDynamic && gpu.Status.ActiveIsolationMode == "" {
			gpu.Status.ActiveIsolationMode = alloc.Isolation
		}
		remaining--
	}
	if remaining != 0 {
		return false
	}

	for name, gpu := range working {
		original := inflight[name]
		if original == nil {
			continue
		}
		original.Status.Available = gpu.Status.Available.DeepCopy()
		original.Status.ActiveIsolationMode = gpu.Status.ActiveIsolationMode
	}
	return true
}

func (e *NodeExpander) checkGPUFitForNewNode(pod *corev1.Pod, gpus []*tfv1.GPU) bool {
	allocRequest, _, err := utils.ComposeAllocationRequest(e.ctx, pod)
	if err != nil {
		return false
	}
	filteredGPUs, _, err := e.allocator.Filter(allocRequest, gpus, false)
	if err != nil || len(filteredGPUs) == 0 {
		return false
	}
	e.logger.Info("GPU fit for new node", "pod", pod.Name, "namespace", pod.Namespace)
	return true
}

func (e *NodeExpander) createGPUNodeClaim(ctx context.Context, pod *corev1.Pod, preparedNode *corev1.Node) error {
	owners := preparedNode.GetOwnerReferences()
	isKarpenterNodeClaim := false
	isGPUNodeClaim := false
	controlledBy := &metav1.OwnerReference{}
	for _, owner := range owners {
		controlledBy = &owner
		// Karpenter owner reference is not controller reference
		if owner.Kind == constants.KarpenterNodeClaimKind {
			isKarpenterNodeClaim = true
			break
		} else if owner.Kind == tfv1.GPUNodeClaimKind {
			isGPUNodeClaim = true
			break
		}
	}
	if !isKarpenterNodeClaim && !isGPUNodeClaim {
		e.logger.Info("node is not owned by any known provisioner, skip expansion", "node", preparedNode.Name)
		return fmt.Errorf("node is not owned by any known provisioner, skip expansion")
	}
	e.logger.Info("start expanding node from existing template node", "newNodeClaimName", preparedNode.Name)
	if isKarpenterNodeClaim {
		// Check if controllerMeta's parent is GPUNodeClaim using unstructured object
		return e.handleKarpenterNodeClaim(ctx, pod, preparedNode, controlledBy)
	} else if isGPUNodeClaim {
		// Running in Provisioning mode, clone the parent GPUNodeClaim and apply
		e.logger.Info("node is controlled by GPUNodeClaim, cloning another to expand node", "newNode", preparedNode.Name)
		return e.cloneGPUNodeClaim(ctx, pod, preparedNode, controlledBy)
	}
	return nil
}

// handleKarpenterNodeClaim handles the case where the controller is a Karpenter NodeClaim
// It checks if the NodeClaim's parent is a GPUNodeClaim and handles accordingly
func (e *NodeExpander) handleKarpenterNodeClaim(ctx context.Context, pod *corev1.Pod, preparedNode *corev1.Node, controlledBy *metav1.OwnerReference) error {
	// Get the NodeClaim using unstructured object to query its parent
	nodeClaim := &karpv1.NodeClaim{}
	nodeClaimKey := client.ObjectKey{Name: controlledBy.Name}
	if err := e.client.Get(ctx, nodeClaimKey, nodeClaim); err != nil {
		e.logger.Error(err, "failed to get NodeClaim", "nodeClaimName", controlledBy.Name)
		return fmt.Errorf("failed to get NodeClaim %s: %w", controlledBy.Name, err)
	}

	// Check if the NodeClaim has owner references
	ownerRefs := nodeClaim.GetOwnerReferences()
	var nodeClaimParent *metav1.OwnerReference
	hasNodePoolParent := false

	for _, owner := range ownerRefs {
		if owner.Kind == constants.KarpenterNodePoolKind {
			hasNodePoolParent = true
		}
		if owner.Controller != nil && *owner.Controller {
			nodeClaimParent = &owner
			break
		}
	}

	if nodeClaimParent != nil && nodeClaimParent.Kind == tfv1.GPUNodeClaimKind {
		// Parent is GPUNodeClaim, clone it and let cloudprovider module create real GPUNode
		e.logger.Info("NodeClaim parent is GPUNodeClaim, cloning another to expand node",
			"controlledBy", controlledBy.Name, "gpuNodeClaimParent", nodeClaimParent.Name)
		return e.cloneGPUNodeClaim(ctx, pod, preparedNode, nodeClaimParent)
	} else if hasNodePoolParent {
		// owned by Karpenter node pool, create NodeClaim directly with special label identifier
		e.logger.Info("NodeClaim owned by Karpenter Pool, creating Karpenter NodeClaim to expand node",
			"controlledBy", controlledBy.Name)
		return e.createKarpenterNodeClaimDirect(ctx, pod, preparedNode, nodeClaim)
	} else {
		return fmt.Errorf("NodeClaim has no valid parent, can not expand node, should not happen")
	}
}

// cloneGPUNodeClaim clones a GPUNodeClaim and lets the cloudprovider module create real GPUNode
func (e *NodeExpander) cloneGPUNodeClaim(ctx context.Context, pod *corev1.Pod, preparedNode *corev1.Node, gpuNodeClaimOwner *metav1.OwnerReference) error {
	// Get the original GPUNodeClaim
	originalGPUNodeClaim := &tfv1.GPUNodeClaim{}
	gpuNodeClaimKey := client.ObjectKey{Name: gpuNodeClaimOwner.Name}
	if err := e.client.Get(ctx, gpuNodeClaimKey, originalGPUNodeClaim); err != nil {
		e.logger.Error(err, "failed to get original GPUNodeClaim", "gpuNodeClaimName", gpuNodeClaimOwner.Name)
		return fmt.Errorf("failed to get original GPUNodeClaim %s: %w", gpuNodeClaimOwner.Name, err)
	}

	// Clone the GPUNodeClaim with a new name
	if originalGPUNodeClaim.Labels == nil {
		return fmt.Errorf("original GPUNodeClaim %s has no labels, can not clone for expansion", gpuNodeClaimOwner.Name)
	}
	newGPUNodeClaim := originalGPUNodeClaim.DeepCopy()
	if newGPUNodeClaim.Labels == nil {
		newGPUNodeClaim.Labels = make(map[string]string, 2)
	}
	newGPUNodeClaim.Labels[constants.KarpenterExpansionLabel] = preparedNode.Name
	newGPUNodeClaim.Name = originalGPUNodeClaim.Labels[constants.LabelKeyOwner] + "-" + rand.String(8)
	// Keep metadata.Name and spec.NodeName in lock-step; the rest of the
	// provisioning pipeline (cloudprovider, controller) keys off NodeName.
	newGPUNodeClaim.Spec.NodeName = newGPUNodeClaim.Name
	// Strip server-side fields so apiserver accepts the Create; OwnerReferences
	// are preserved so ownership stays consistent with the source claim.
	newGPUNodeClaim.ResourceVersion = ""
	newGPUNodeClaim.UID = ""
	newGPUNodeClaim.Generation = 0
	newGPUNodeClaim.CreationTimestamp = metav1.Time{}
	newGPUNodeClaim.DeletionTimestamp = nil
	newGPUNodeClaim.ManagedFields = nil
	newGPUNodeClaim.Status = tfv1.GPUNodeClaimStatus{}

	// Create the new GPUNodeClaim
	if err := e.client.Create(ctx, newGPUNodeClaim); err != nil {
		e.eventRecorder.Eventf(pod, nil, corev1.EventTypeWarning, "NodeExpansionFailed", "CreateFailed",
			"failed to create new GPUNodeClaim: %v", err)
		return fmt.Errorf("failed to create new GPUNodeClaim: %w", err)
	}
	metrics.SetAutoscalingMetrics(pod.Annotations[constants.GpuPoolKey], true)
	e.eventRecorder.Eventf(pod, nil, corev1.EventTypeNormal, "NodeExpansionCompleted", "Created",
		"created new GPUNodeClaim for node expansion: %s", newGPUNodeClaim.Name)
	e.logger.Info("created new GPUNodeClaim for node expansion", "pod", pod.Name, "namespace", pod.Namespace, "gpuNodeClaim", newGPUNodeClaim.Name, "sourceNode", preparedNode.Name)
	return nil
}

// createKarpenterNodeClaimDirect creates a Karpenter NodeClaim directly with special label identifier
// when running GPUPool in AutoSelect mode and Karpenter manage its Nodes, no GPUNodeClaim is created
func (e *NodeExpander) createKarpenterNodeClaimDirect(ctx context.Context, pod *corev1.Pod, preparedNode *corev1.Node, nodeClaim *karpv1.NodeClaim) error {
	return e.createKarpenterNodeClaim(ctx, pod, preparedNode, nodeClaim, nil)
}

// createKarpenterNodeClaim creates the NodeClaim of a new node from the
// NodeClaim of a template node. With replacement nil the node is requested for
// the pending pod. Otherwise it is requested on reserved capacity only, for
// the workers of a node billed by the hour, see RequestReservedReplacement;
// pod is then the first of those workers and only supplies the node
// requirements, it is running and gets no events.
func (e *NodeExpander) createKarpenterNodeClaim(
	ctx context.Context,
	pod *corev1.Pod,
	preparedNode *corev1.Node,
	nodeClaim *karpv1.NodeClaim,
	replacement *ReservedReplacementRequest,
) error {
	spec := nodeClaim.DeepCopy().Spec
	spec.Resources.Requests = nodeClaimRequests(pod, replacement)
	labels := make(map[string]string, 4)
	for _, owner := range nodeClaim.OwnerReferences {
		if owner.Kind != constants.KarpenterNodePoolKind {
			continue
		}
		nodePool := &karpv1.NodePool{}
		if err := e.client.Get(ctx, client.ObjectKey{Name: owner.Name}, nodePool); err != nil {
			return fmt.Errorf("failed to get Karpenter NodePool %s: %w", owner.Name, err)
		}
		poolRequirements := append([]karpv1.NodeSelectorRequirementWithMinValues(nil), nodePool.Spec.Template.Spec.Requirements...)
		poolKeys := make(map[string]struct{}, len(poolRequirements))
		for _, requirement := range poolRequirements {
			poolKeys[requirement.Key] = struct{}{}
		}
		for key, value := range nodePool.Spec.Template.Labels {
			labels[key] = value
		}
		labels[karpv1.NodePoolLabelKey] = nodePool.Name
		if nodeClassRef := nodePool.Spec.Template.Spec.NodeClassRef; nodeClassRef != nil {
			labels[karpv1.NodeClassLabelKey(nodeClassRef.GroupKind())] = nodeClassRef.Name
		}
		for key := range labels {
			// Karpenter layers NodeClaim labels into its requirements. Do not
			// append a stale requirement for the same key from the source claim.
			poolKeys[key] = struct{}{}
		}
		reservedNarrowingDropped := false
		for _, requirement := range spec.Requirements {
			if _, exists := poolKeys[requirement.Key]; exists {
				continue
			}
			if isReservedCapacityNarrowing(requirement) {
				reservedNarrowingDropped = true
			}
			// A source NodeClaim contains the concrete instance type, zone, and
			// region selected for that node, and the capacity reservation if
			// it was launched into one. The replacement must use the
			// NodePool's alternatives so Karpenter can select another available
			// offering, which is reserved capacity first whenever the NodePool
			// allows it and some is left.
			if requirement.Key == corev1.LabelInstanceTypeStable ||
				requirement.Key == corev1.LabelTopologyZone ||
				requirement.Key == corev1.LabelTopologyRegion ||
				isResolvedReservationRequirement(requirement) {
				continue
			}
			poolRequirements = append(poolRequirements, requirement)
		}
		if reservedNarrowingDropped {
			// The NodePool says nothing about the capacity type and the
			// template node runs on reserved capacity. Ask for reserved or
			// on-demand: Karpenter launches into a reservation as long as one
			// has room and falls back to on-demand by itself, where a claim
			// for reserved alone would fail once the reservations are full.
			// Spot is left out, a node that can be reclaimed at any time is
			// not what the copy of a reserved node should turn into. The
			// requirement never widens what a NodePool declares, as Karpenter
			// replaces a node whose capacity type its NodePool does not allow.
			poolRequirements = append(poolRequirements, karpv1.NodeSelectorRequirementWithMinValues{
				NodeSelectorRequirement: corev1.NodeSelectorRequirement{
					Key:      karpv1.CapacityTypeLabelKey,
					Operator: corev1.NodeSelectorOpIn,
					Values:   []string{karpv1.CapacityTypeReserved, karpv1.CapacityTypeOnDemand},
				},
			})
		}
		spec.Requirements = poolRequirements
		break
	}
	labelRequirements := make(map[string][]string, len(labels))
	for key, value := range labels {
		labelRequirements[key] = []string{value}
	}
	if !mergeKarpenterRequirements(&spec, labelRequirements) {
		return fmt.Errorf("karpenter node pool labels do not intersect with its requirements")
	}
	var selectedCandidate expansionCandidate
	candidateFound := false
	for _, candidate := range e.expansionCandidatesToTry(pod) {
		candidateSpec := (&karpv1.NodeClaim{Spec: spec}).DeepCopy().Spec
		if !mergeKarpenterRequirements(&candidateSpec, candidate.requirements) ||
			!mergeExtraKarpenterRequirements(&candidateSpec, candidate.extra) {
			continue
		}
		spec = candidateSpec
		selectedCandidate = candidate
		candidateFound = true
		break
	}
	if !candidateFound {
		e.expansionEventf(pod, replacement, corev1.EventTypeWarning, "NodeExpansionCandidatesExhausted", "Exhausted",
			"all Karpenter expansion requirement candidates have failed")
		return fmt.Errorf("all Karpenter expansion requirement candidates have failed for pod %s/%s", pod.Namespace, pod.Name)
	}
	for key, value := range customLabelsFromRequirements(spec.Requirements) {
		// A NodePool may list several capacity reservations. Which one the
		// node lands in is the provider's choice at launch; a label would pin
		// the NodeClaim to the first of them.
		if isCapacityReservationKey(key) {
			continue
		}
		if _, exists := labels[key]; !exists {
			labels[key] = value
		}
	}

	// Create NodeClaim from the prepared node
	newNodeClaim := &karpv1.NodeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:            preparedNode.Name,
			Labels:          labels,
			Annotations:     make(map[string]string, 4),
			OwnerReferences: nodeClaim.OwnerReferences,
		},
		Spec: spec,
	}
	// Add special label to indicate this is for node expansion of "preparedNode"
	// When GPUNode controller reconciles, check and call RemoveInFlightNode
	newNodeClaim.Labels[constants.KarpenterExpansionLabel] = newNodeClaim.Name

	// Keep source annotations, but rebuild labels from the NodePool template.
	// Source NodeClaim labels include provider-resolved instance properties that
	// would constrain the replacement to the same offering.
	for k, v := range nodeClaim.Annotations {
		// Expansion copies should not inherit do-not-disrupt protection; otherwise reclaimed nodes can get stuck.
		if shouldSkipAnnotationCopy(k, v) {
			continue
		}
		if isNotAutoAddedKarpenterKeys(k) {
			newNodeClaim.Annotations[k] = v
		}
	}

	// Set after the copy above so that markers of the source NodeClaim, if it
	// is itself still protected, do not carry over.
	if replacement != nil {
		return e.createReservedReplacementNodeClaim(ctx, newNodeClaim, replacement)
	}
	protectExpansionNodeClaim(newNodeClaim, pod, time.Now())

	// Create the NodeClaim
	if err := e.client.Create(ctx, newNodeClaim); err != nil {
		e.eventRecorder.Eventf(pod, nil, corev1.EventTypeWarning, "NodeExpansionFailed", "CreateFailed",
			"failed to create new NodeClaim: %v", err)
		return fmt.Errorf("failed to create NodeClaim: %w", err)
	}
	metrics.SetAutoscalingMetrics(pod.Annotations[constants.GpuPoolKey], true)
	e.inFlightNodeClaims.Store(newNodeClaim.Name, inFlightNodeClaim{
		podKey:       client.ObjectKey{Namespace: pod.Namespace, Name: pod.Name},
		podUID:       pod.UID,
		nodeClaimUID: newNodeClaim.UID,
		candidate:    selectedCandidate.candidate,
		nodePool:     labels[karpv1.NodePoolLabelKey],
	})
	e.eventRecorder.Eventf(pod, nil, corev1.EventTypeNormal, "NodeExpansionCompleted", "Created",
		"created new NodeClaim for node expansion: %s", newNodeClaim.Name)
	e.logger.Info("created new NodeClaim for node expansion", "pod", pod.Name, "namespace", pod.Namespace, "nodeClaim", newNodeClaim.Name)

	return nil
}

func nodeClaimRequestsForPod(pod *corev1.Pod) corev1.ResourceList {
	requests := resourcehelper.PodRequests(pod, resourcehelper.PodResourcesOptions{})
	for name := range requests {
		if strings.HasPrefix(string(name), constants.Domain+"/") {
			delete(requests, name)
		}
	}
	requests[corev1.ResourcePods] = resource.MustParse("1")
	return requests
}

func podKarpenterRequirementValues(pod *corev1.Pod) map[string][]string {
	valuesByKey := make(map[string][]string)
	if pod == nil {
		return valuesByKey
	}
	setValues := func(key string, values ...string) {
		if key != corev1.LabelInstanceTypeStable && key != corev1.LabelTopologyZone && key != corev1.LabelTopologyRegion {
			return
		}
		unique := make([]string, 0, len(values))
		seen := make(map[string]struct{}, len(values))
		for _, value := range values {
			if value != "" {
				if _, exists := seen[value]; !exists {
					unique = append(unique, value)
					seen[value] = struct{}{}
				}
			}
		}
		if current, exists := valuesByKey[key]; exists {
			allowed := make(map[string]struct{}, len(unique))
			for _, value := range unique {
				allowed[value] = struct{}{}
			}
			intersection := make([]string, 0, len(current))
			for _, value := range current {
				if _, ok := allowed[value]; ok {
					intersection = append(intersection, value)
				}
			}
			valuesByKey[key] = intersection
			return
		}
		valuesByKey[key] = unique
	}
	for key, value := range pod.Spec.NodeSelector {
		setValues(key, value)
	}
	return valuesByKey
}

func mergeKarpenterRequirements(spec *karpv1.NodeClaimSpec, valuesByKey map[string][]string) bool {
	if spec == nil {
		return false
	}
	merged := append([]karpv1.NodeSelectorRequirementWithMinValues(nil), spec.Requirements...)
	for i := range merged {
		merged[i].Values = append([]string(nil), merged[i].Values...)
	}
	for key, values := range valuesByKey {
		values = uniqueStrings(values)
		if len(values) == 0 {
			continue
		}
		matched := false
		minValues := 0
		remaining := make([]karpv1.NodeSelectorRequirementWithMinValues, 0, len(merged)+1)
		for _, requirement := range merged {
			if requirement.Key != key {
				remaining = append(remaining, requirement)
				continue
			}
			matched = true
			var compatible bool
			values, compatible = intersectKarpenterRequirementValues(requirement, values)
			if !compatible {
				return false
			}
			if requirement.MinValues != nil && *requirement.MinValues > minValues {
				minValues = *requirement.MinValues
			}
		}
		if minValues > len(values) {
			return false
		}
		sort.Strings(values)
		mergedRequirement := karpv1.NodeSelectorRequirementWithMinValues{
			NodeSelectorRequirement: corev1.NodeSelectorRequirement{
				Key: key, Operator: corev1.NodeSelectorOpIn, Values: values,
			},
		}
		if matched && minValues > 0 {
			mergedRequirement.MinValues = &minValues
		}
		merged = append(remaining, mergedRequirement)
	}
	spec.Requirements = merged
	sort.Slice(spec.Requirements, func(i, j int) bool {
		if spec.Requirements[i].Key == spec.Requirements[j].Key {
			return spec.Requirements[i].Operator < spec.Requirements[j].Operator
		}
		return spec.Requirements[i].Key < spec.Requirements[j].Key
	})
	return true
}

func intersectKarpenterRequirementValues(requirement karpv1.NodeSelectorRequirementWithMinValues, values []string) ([]string, bool) {
	allowed := make(map[string]struct{}, len(requirement.Values))
	for _, value := range requirement.Values {
		allowed[value] = struct{}{}
	}
	result := make([]string, 0, len(values))
	switch requirement.Operator {
	case corev1.NodeSelectorOpIn:
		for _, value := range values {
			if _, exists := allowed[value]; exists {
				result = append(result, value)
			}
		}
	case corev1.NodeSelectorOpNotIn:
		for _, value := range values {
			if _, excluded := allowed[value]; !excluded {
				result = append(result, value)
			}
		}
	case corev1.NodeSelectorOpExists:
		result = append(result, values...)
	case corev1.NodeSelectorOpDoesNotExist:
		return nil, false
	case corev1.NodeSelectorOpGt, corev1.NodeSelectorOpLt:
		if len(requirement.Values) != 1 {
			return nil, false
		}
		boundary, err := strconv.Atoi(requirement.Values[0])
		if err != nil {
			return nil, false
		}
		for _, value := range values {
			number, err := strconv.Atoi(value)
			if err != nil {
				continue
			}
			if requirementMatchesNumber(requirement.Operator, number, boundary) {
				result = append(result, value)
			}
		}
	default:
		return nil, false
	}
	return result, len(result) > 0
}

func requirementMatchesNumber(operator corev1.NodeSelectorOperator, value, boundary int) bool {
	switch operator {
	case corev1.NodeSelectorOpGt:
		return value > boundary
	case corev1.NodeSelectorOpLt:
		return value < boundary
	default:
		return false
	}
}

func uniqueStrings(values []string) []string {
	unique := make([]string, 0, len(values))
	seen := make(map[string]struct{}, len(values))
	for _, value := range values {
		if value == "" {
			continue
		}
		if _, exists := seen[value]; exists {
			continue
		}
		seen[value] = struct{}{}
		unique = append(unique, value)
	}
	return unique
}

func isNotAutoAddedKarpenterKeys(k string) bool {
	if strings.HasPrefix(k, "karpenter.") {
		// others are cloud provider's label and annotation, should not copy, wait for cloud provider to add
		return strings.HasPrefix(k, "karpenter.sh") || strings.HasPrefix(k, "karpenter.k8s.io")
	}
	return true
}

func shouldSkipAnnotationCopy(k, v string) bool {
	return k == "karpenter.sh/do-not-disrupt" && strings.EqualFold(v, "true")
}

// ProcessRejectedPodForTesting does for a Pod the scheduler rejected what
// UnscheduledPodHandler does, without its buffer delay: a round of expansion
// candidates that is exhausted starts over, then the expansion runs.
func (e *NodeExpander) ProcessRejectedPodForTesting(ctx context.Context, pod *corev1.Pod) error {
	e.resetExpansionCandidatesForNewRound(pod)
	return e.ProcessExpansion(ctx, pod)
}
