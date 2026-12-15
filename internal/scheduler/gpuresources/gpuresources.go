package gpuresources

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/config"
	"github.com/NexusGPU/tensor-fusion/internal/gang"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator/filter"
	"github.com/NexusGPU/tensor-fusion/internal/indexallocator"
	"github.com/NexusGPU/tensor-fusion/internal/metrics"
	"github.com/NexusGPU/tensor-fusion/internal/quota"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/samber/lo"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/util/retry"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const Name = "GPUResourcesFit"
const CycleStateAllocateRequest = "allocateRequest"
const CycleStateGPUSchedulingResult = "gpuSchedulingResult"
const SchedulerSimulationKey = "schedulerSimulation"
const CycleStateProgressiveNodeNames = "progressiveNodeNames"

var _ fwk.PreFilterPlugin = &GPUFit{}
var _ fwk.PreEnqueuePlugin = &GPUFit{}
var _ fwk.FilterPlugin = &GPUFit{}
var _ fwk.ScorePlugin = &GPUFit{}
var _ fwk.PermitPlugin = &GPUFit{}
var _ fwk.ReservePlugin = &GPUFit{}
var _ fwk.PreBindPlugin = &GPUFit{}
var _ fwk.PostBindPlugin = &GPUFit{}
var _ fwk.PostFilterPlugin = &GPUFit{}
var _ fwk.EnqueueExtensions = &GPUFit{}

type GPUFit struct {
	logger         *klog.Logger
	fh             fwk.Handle
	client         client.Client
	allocator      *gpuallocator.GpuAllocator
	indexAllocator *indexallocator.IndexAllocator
	gangManager    *gang.Manager
	ctx            context.Context
	cfg            *config.GPUFitConfig

	// allocatorSync holds the wake-ups that wait for the allocator's store to
	// catch up with a GPU event; see wakeAfterAllocatorSync.
	allocatorSync allocatorSyncState

	// indexWaiters tracks Pods parked in Permit waiting for a (node, index) slot
	// to become free so they are woken immediately on index release.
	indexWaitMu  sync.Mutex
	indexWaiters map[nodeIndexKey][]types.UID
}

type nodeIndexKey struct {
	nodeName string
	index    int
}

const (
	indexPermitWaitTimeout      = 60 * time.Second
	EventReasonPodIndexWaiting  = "PodIndexWaiting"
	EventReasonPodIndexConflict = "PodIndexConflict"
)

type GPUSchedulingStateData struct {
	// PreFilter stage compose valid nodes and their GPUs.
	// Read-only after PreFilter: Filter runs for many nodes in parallel and
	// shares this state (Clone returns the same pointer).
	NodeGPUs map[string][]*tfv1.GPU

	// Filter stage: node name -> NodeGPUs entry minus the whole GPUs reserved
	// for nominated shared pods. Only set for nodes that have such reservations.
	NodeGPUsAfterNominatedReservation sync.Map

	// Score stage compose each node's each GPU's score,
	// node store is sum of GPU score
	ValidNodeGPUScore map[string]map[string]int

	ValidNodeNotMatchingGPUScore map[string]map[string]int

	// In Reserve stage, bind GPUs to pod, update allocator cache
	// In PostBind stage, fetch final GPUs call Pod patch API to update annotation
	FinalGPUs []string

	// Preempt pods
	PreemptPods sync.Map

	// IsPreemption
	IsPreemption bool

	// ScoringStrategy
	ScoringStrategy gpuallocator.Strategy

	// Score stage: node name -> nodeScoreTraits, read by NormalizeScore.
	// Score runs for many nodes in parallel.
	nodeScoreTraits sync.Map

	// Gang scheduling info for Permit stage
	GangWaitingInfo *gang.WaitingPodInfo

	// Pod index lock acquired during Permit/PreBind for cleanup in Unreserve
	IndexOccupied bool
	IndexNodeName string
	IndexValue    int
}

func (p *GPUSchedulingStateData) Clone() fwk.StateData {
	return p
}

// candidateGPUs returns the GPUs the pod may still use on the node: the
// PreFilter result minus the whole GPUs Filter reserved for nominated shared pods.
func (p *GPUSchedulingStateData) candidateGPUs(nodeName string) ([]*tfv1.GPU, bool) {
	if remaining, ok := p.NodeGPUsAfterNominatedReservation.Load(nodeName); ok {
		return remaining.([]*tfv1.GPU), true
	}
	gpus, ok := p.NodeGPUs[nodeName]
	return gpus, ok
}

// nodeScoreTraits is what NormalizeScore needs to know about a scored node.
type nodeScoreTraits struct {
	// reservedCapacity: the node runs on reserved capacity.
	reservedCapacity bool
	// indexOccupied: Score ranked the node last because another Pending pod
	// holds this pod's index on it; it must stay last.
	indexOccupied bool
}

type ProgressiveNodeNamesState struct {
	NodeNames sets.Set[string]
}

func (p *ProgressiveNodeNamesState) Clone() fwk.StateData {
	return p
}

type PluginFactoryFunc func(ctx context.Context, obj runtime.Object, handle fwk.Handle) (fwk.Plugin, error)

func NewWithDeps(allocator *gpuallocator.GpuAllocator, indexAllocator *indexallocator.IndexAllocator, gangManager *gang.Manager, client client.Client) PluginFactoryFunc {
	return func(ctx context.Context, obj runtime.Object, handle fwk.Handle) (fwk.Plugin, error) {
		target := &config.GPUFitConfig{}
		if unknown, ok := obj.(*runtime.Unknown); ok {
			if err := json.Unmarshal(unknown.Raw, target); err != nil {
				return nil, err
			}
		}
		lh := klog.FromContext(ctx).WithValues("plugin", Name)
		lh.Info("Creating new GPUFit plugin")
		c := &GPUFit{
			logger:         &lh,
			fh:             handle,
			cfg:            target,
			allocator:      allocator,
			indexAllocator: indexAllocator,
			gangManager:    gangManager,
			ctx:            ctx,
			client:         client,
			indexWaiters:   make(map[nodeIndexKey][]types.UID),
		}
		lh.Info("Created new GPUFit plugin", "plugin", c)

		if indexAllocator != nil {
			indexAllocator.RegisterIndexReleaseCallback(c.onNodeIndexReleased)
		}

		// Set framework handle on gang manager so it can call Allow/Reject on waiting pods
		if gangManager != nil {
			gangManager.SetClient(client)
			gangManager.SetFrameworkHandle(handle)
		}

		allocator.SetMaxWorkerPerNode(target.MaxWorkerPerNode)
		allocator.SetPreferReservedCapacity(target.GetPreferReservedCapacity())
		return c, nil
	}
}

func (s *GPUFit) Name() string {
	return Name
}

// PreEnqueue gates pods at the entrance of the scheduling queue. For gang pods,
// it deflects entry until enough peers exist so the queue is not flooded with
// pods that cannot reach quorum; non-gang pods always pass. A non-Success
// return parks the pod in the unschedulable queue until a QueueingHint
// (gangQueueingHint / queueingHint below) fires on a relevant event.
func (s *GPUFit) PreEnqueue(ctx context.Context, pod *v1.Pod) *fwk.Status {
	if !utils.IsTensorFusionWorker(pod) {
		return nil
	}
	if s.gangManager == nil {
		return nil
	}
	if err := s.gangManager.PreEnqueue(ctx, pod); err != nil {
		return fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "gang PreEnqueue: "+err.Error())
	}
	return nil
}

func (s *GPUFit) PreFilter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, _ []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	// Handle progressive migration case
	if utils.IsProgressiveMigration() && utils.HasGPUResourceRequest(pod) {
		nodeNames := s.allocator.ListNonUsingNodes()
		state.Write(CycleStateProgressiveNodeNames, &ProgressiveNodeNamesState{NodeNames: nodeNames})
		s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeNormal, "ScheduleWithNativeGPU",
			"Scheduling non-TF workload for progressive migration",
			"use native GPU resources, available native GPU nodes: "+strconv.Itoa(len(nodeNames)))
		return &fwk.PreFilterResult{
			NodeNames: nodeNames,
		}, fwk.NewStatus(fwk.Success, "progressive migration for native resources claim")
	}

	// Skip non tensor-fusion mode
	if !utils.IsTensorFusionWorker(pod) {
		return nil, fwk.NewStatus(fwk.Skip, "skip for non tensor-fusion mode")
	}

	// Check gang scheduling pre-filter
	if s.gangManager != nil {
		if err := s.gangManager.PreFilter(ctx, pod); err != nil {
			s.logger.Info("Gang scheduling PreFilter failed", "pod", pod.Name, "error", err)
			return nil, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "gang scheduling pre-filter: "+err.Error())
		}
	}

	// Handle tensor-fusion mode scheduling
	s.logger.Info("checking GPU node resources for pod", "pod", pod.Name)
	allocRequest, reason, err := utils.ComposeAllocationRequest(s.ctx, pod)
	if err != nil {
		return nil, fwk.NewStatus(fwk.Error, reason)
	}
	state.Write(CycleStateAllocateRequest, allocRequest)

	simulateScheduleFilterDetail, err := state.Read(constants.SchedulerSimulationKey)
	isSimulateSchedule := err == nil

	filteredGPUs, filterDetails, err := s.allocator.CheckQuotaAndFilter(ctx, allocRequest, isSimulateSchedule)

	if isSimulateSchedule {
		filterState := simulateScheduleFilterDetail.(*gpuallocator.SimulateSchedulingFilterDetail)
		filterState.FilterStageDetails = filterDetails
		state.Write(constants.SchedulerSimulationKey, filterState)
	}

	if err != nil {
		metrics.SetSchedulerMetrics(allocRequest.PoolName, false)
		s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeWarning, "GPUQuotaOrCapacityNotEnough",
			"check quota and filter", "TensorFusion schedule failed, no enough resource or quotas: "+err.Error())
		s.logger.Error(err, "failed to check quota and filter", "pod", pod.Name)

		if quotaErr, ok := err.(*quota.QuotaExceededError); ok {
			if quotaErr.Unresolvable {
				return nil, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, quotaErr.Error())
			} else {
				return nil, fwk.NewStatus(fwk.Unschedulable, err.Error())
			}
		} else {
			return nil, fwk.NewStatus(fwk.Unschedulable, err.Error())
		}
	}

	// For partitioned mode, match partition template if not already specified
	if allocRequest.Isolation == tfv1.IsolationModePartitioned && allocRequest.PartitionTemplateID == "" {
		matchedGPU, partitionMatch, err := s.allocator.GetMatchedPartition(allocRequest, filteredGPUs)
		if err != nil {
			metrics.SetSchedulerMetrics(allocRequest.PoolName, false)
			s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeWarning, "PartitionTemplateMatchFailed",
				"match partition template", "Failed to match partition template: "+err.Error())
			s.logger.Error(err, "failed to match partition template", "pod", pod.Name)
			return nil, fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("no suitable partition template: %v", err))
		}

		// Set partition template ID in alloc request
		allocRequest.PartitionTemplateID = partitionMatch.TemplateID
		s.logger.Info("Matched partition template in PreFilter",
			"pod", pod.Name,
			"gpu", matchedGPU.Name,
			"template", allocRequest.PartitionTemplateID,
			"score", partitionMatch.Score)

		// Update state with the updated alloc request
		state.Write(CycleStateAllocateRequest, allocRequest)
	}

	validNodesValidGPUs := lo.GroupBy(filteredGPUs, func(gpu *tfv1.GPU) string {
		return gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
	})
	validNodeNonMatchingGPUs := make(map[string][]*tfv1.GPU, len(validNodesValidGPUs))

	cnt := 0
	allGPUNodeNames := sets.New[string]()
	nodeGPUs := s.allocator.GetNodeGpuStore()
	for k := range nodeGPUs {
		allGPUNodeNames.Insert(k)
	}
	for k, matchedGPUs := range validNodesValidGPUs {
		cnt++

		// get all GPUs on this node
		allGPUs := nodeGPUs[k]

		// all GPUs on this node matched, skip check non-matched GPU score
		total := len(allGPUs)
		matched := len(matchedGPUs)
		if total == matched {
			continue
		}

		preAllocSize := total - matched
		if preAllocSize <= 0 {
			s.logger.Error(nil, "Filtering GPU error, unexpected less than 0", "pod",
				pod.Name, "node", k, "totalGPU count", total, "matchedGPU count", matched)
			preAllocSize = 2
		}
		// range if it's not in validNodesValidGPUs, add to validNodeNonMatchingGPUs
		validNodeNonMatchingGPUs[k] = make([]*tfv1.GPU, 0, preAllocSize)
		for gpuName, gpu := range allGPUs {
			if !s.allocator.IsGPUIsolationCompatible(gpu, allocRequest.Isolation) {
				continue
			}
			seen := false
			// just loop because the number always <= 8/16
			for _, matchedGPU := range matchedGPUs {
				if gpuName == matchedGPU.Name {
					seen = true
					break
				}
			}
			if !seen {
				validNodeNonMatchingGPUs[k] = append(validNodeNonMatchingGPUs[k], gpu)
			}
		}
	}
	s.logger.Info("filtered valid node GPUs", "nodes count", cnt, "pod", pod.Name)

	strategy := s.allocator.GetScoringStrategy(s.cfg, allocRequest)
	// assign score based on different strategies
	score := s.allocator.Score(ctx, strategy, allocRequest, validNodesValidGPUs)
	// if some GPUs are filtered out but Node is valid, assign score for calculating node average score
	notMatchingGPUScore := s.allocator.Score(ctx, strategy, allocRequest, validNodeNonMatchingGPUs)

	s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeNormal, "PreScheduleDone", "pre filter for TensorFusion workload",
		"TensorFusion pre schedule done, valid GPU node count: "+strconv.Itoa(cnt))

	if s.logger.V(6).Enabled() {
		jsonStr, _ := json.Marshal(validNodesValidGPUs)
		scoreJsonStr, _ := json.Marshal(score)
		s.logger.V(6).Info("PreFilterResult", "validNodeGPUs", jsonStr, "score", scoreJsonStr)
	}

	state.Write(CycleStateGPUSchedulingResult, &GPUSchedulingStateData{
		NodeGPUs:                     validNodesValidGPUs,
		ValidNodeGPUScore:            score,
		ValidNodeNotMatchingGPUScore: notMatchingGPUScore,
		FinalGPUs:                    []string{},
		PreemptPods:                  sync.Map{},
		ScoringStrategy:              strategy,
		IsPreemption:                 false,
	})

	return &fwk.PreFilterResult{
		NodeNames: allGPUNodeNames,
	}, fwk.NewStatus(fwk.Success)
}

func (s *GPUFit) PreFilterExtensions() fwk.PreFilterExtensions {
	return s
}

func (s *GPUFit) AddPod(ctx context.Context, state fwk.CycleState, pod *v1.Pod, podInfoToAdd fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	stateData, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		return fwk.NewStatus(fwk.Error, err.Error())
	}
	stateDataParsed := stateData.(*GPUSchedulingStateData)
	if pods, ok := stateDataParsed.PreemptPods.Load(nodeInfo.Node().Name); ok {
		podsParsed := pods.(sets.Set[types.NamespacedName])

		nameNs := types.NamespacedName{
			Namespace: podInfoToAdd.GetPod().Namespace,
			Name:      podInfoToAdd.GetPod().Name,
		}
		if podsParsed.Has(nameNs) {
			podsParsed.Delete(nameNs)
		}
	}
	return fwk.NewStatus(fwk.Success, "")
}

func (s *GPUFit) RemovePod(ctx context.Context, state fwk.CycleState, pod *v1.Pod, podInfoToRemove fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	stateData, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		if fwk.ErrNotFound == err {
			stateData = &GPUSchedulingStateData{
				PreemptPods: sync.Map{},
			}
			state.Write(CycleStateGPUSchedulingResult, stateData)
		} else {
			return fwk.NewStatus(fwk.Error, err.Error())
		}
	}
	stateDataParsed := stateData.(*GPUSchedulingStateData)
	stateDataParsed.IsPreemption = true
	if pods, ok := stateDataParsed.PreemptPods.Load(nodeInfo.Node().Name); ok {
		parsedPods := pods.(sets.Set[types.NamespacedName])
		parsedPods.Insert(types.NamespacedName{
			Namespace: podInfoToRemove.GetPod().Namespace,
			Name:      podInfoToRemove.GetPod().Name,
		})
	} else {
		stateDataParsed.PreemptPods.Store(nodeInfo.Node().Name, sets.New(types.NamespacedName{
			Namespace: podInfoToRemove.GetPod().Namespace,
			Name:      podInfoToRemove.GetPod().Name,
		}))
	}
	return fwk.NewStatus(fwk.Success, "")
}

func (s *GPUFit) Filter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	if !utils.IsTensorFusionWorker(pod) {
		return fwk.NewStatus(fwk.Success, "skip for non tensor-fusion mode")
	}

	// Fast-path rejection: the 16 tensor-fusion.ai/index_<hex> extended resources are
	// registered by the hypervisor container's device plugins and share its lifetime.
	// When the hypervisor dies, kubelet zeros these allocatables well before the
	// GPUNode -> GPU phase cascade reaches PhaseFilter. Check index_0 as a proxy
	// (all 16 die together since they're in the same container). Only reject when
	// the key is present AND <= 0 — absence means a non-TF node or one still
	// bootstrapping, which other filters will handle correctly.
	idx0Key := v1.ResourceName(constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0")
	if v, ok := nodeInfo.GetAllocatable().GetScalarResources()[idx0Key]; ok && v <= 0 {
		return fwk.NewStatus(fwk.UnschedulableAndUnresolvable,
			"node tensor-fusion.ai/index_0 allocatable is <= 0, hypervisor likely unhealthy")
	}

	filterResult, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		return fwk.NewStatus(fwk.Error, err.Error())
	}

	// k8s will RemoveAll Pods, and run Filter for high priority pod,
	// then Scheduler framework will reprieve victims one by one until filter returns unschedulable
	if filterResult.(*GPUSchedulingStateData).IsPreemption {
		return s.validatePreemption(state, pod, nodeInfo)
	}

	nodeName := nodeInfo.Node().Name

	// Check if there are higher priority nominated pods waiting for this node's GPU resources
	// This ensures that low priority pods don't steal GPU resources from pods that have already
	// won preemption and are waiting for victims to terminate
	if status := s.checkNominatedPodsGPUReservation(pod, nodeName, filterResult.(*GPUSchedulingStateData)); !status.IsSuccess() {
		return status
	}

	if _, ok := filterResult.(*GPUSchedulingStateData).NodeGPUs[nodeName]; !ok {
		return fwk.NewStatus(fwk.Unschedulable, "GPU not fit")
	}
	return fwk.NewStatus(fwk.Success, "")
}

// checkNominatedPodsGPUReservation checks if there are nominated TensorFusion pods
// on this node and reserves their resources to prevent scheduling conflicts.
func (s *GPUFit) checkNominatedPodsGPUReservation(pod *v1.Pod, nodeName string, schedulingData *GPUSchedulingStateData) *fwk.Status {
	// Filter runs twice per node when nominated pods exist. Always start from
	// the PreFilter result so both passes reserve the same GPUs.
	schedulingData.NodeGPUsAfterNominatedReservation.Delete(nodeName)

	nominatedPodInfos := s.fh.NominatedPodsForNode(nodeName)
	if len(nominatedPodInfos) == 0 {
		return fwk.NewStatus(fwk.Success, "")
	}

	currentPodPriority := int32(0)
	if pod.Spec.Priority != nil {
		currentPodPriority = *pod.Spec.Priority
	}

	availableGPUs := schedulingData.NodeGPUs[nodeName]
	if len(availableGPUs) == 0 {
		return fwk.NewStatus(fwk.Success, "")
	}

	// Calculate resources needed by higher priority nominated pods
	reservedTflops := resource.Quantity{}
	reservedVram := resource.Quantity{}
	sharedReservations := make([]*tfv1.AllocRequest, 0)

	for _, nominatedPodInfo := range nominatedPodInfos {
		nominatedPod := nominatedPodInfo.GetPod()

		// Skip if it's the same pod
		if nominatedPod.UID == pod.UID {
			continue
		}

		// Only consider TensorFusion worker pods
		if !utils.IsTensorFusionWorker(nominatedPod) {
			continue
		}

		nominatedPodPriority := int32(0)
		if nominatedPod.Spec.Priority != nil {
			nominatedPodPriority = *nominatedPod.Spec.Priority
		}

		if !shouldReserveForNominatedPod(pod, nominatedPod) {
			s.logger.V(4).Info("Skipping nominated pod resource reservation",
				"currentPod", pod.Name,
				"nominatedPod", nominatedPod.Name,
				"nominatedPriority", nominatedPodPriority,
				"currentPriority", currentPodPriority)
			continue
		}

		// Get the nominated pod's GPU resource requirements
		nominatedAllocReq, _, err := s.allocator.ComposeAllocationRequest(nominatedPod)
		if err != nil {
			s.logger.V(4).Info("Failed to compose allocation request for nominated pod",
				"nominatedPod", nominatedPod.Name, "error", err)
			continue
		}
		if nominatedAllocReq.Isolation == tfv1.IsolationModeShared {
			// Shared requests intentionally have no TFLOPs/VRAM request before
			// PreBind. They reserve complete physical GPUs instead, so treating
			// their zero-valued numeric request as free would let another pod
			// consume a GPU that the nominated pod is waiting to claim.
			sharedReservations = append(sharedReservations, nominatedAllocReq)
			continue
		}

		// Calculate total resources needed (multiply by GPU count for multi-GPU pods)
		// Handle both Tflops and ComputePercent (use GPU capacity to convert)
		var nominatedTflopsPerGPU *resource.Quantity
		if len(availableGPUs) > 0 && availableGPUs[0].Status.Capacity != nil {
			nominatedTflopsPerGPU = utils.GetActualTflops(availableGPUs[0].Status.Capacity.Tflops, nominatedAllocReq.Request)
		}
		if nominatedTflopsPerGPU == nil {
			// Fallback: use Tflops directly (may be 0 if ComputePercent used without capacity)
			nominatedTflopsPerGPU = &nominatedAllocReq.Request.Tflops
		}
		nominatedTflopsTotal := nominatedTflopsPerGPU.DeepCopy()
		nominatedTflopsTotal.Mul(int64(nominatedAllocReq.Count))
		reservedTflops.Add(nominatedTflopsTotal)

		nominatedVramTotal := nominatedAllocReq.Request.Vram.DeepCopy()
		nominatedVramTotal.Mul(int64(nominatedAllocReq.Count))
		reservedVram.Add(nominatedVramTotal)

		s.logger.V(4).Info("Reserving GPU resources for nominated pod",
			"currentPod", pod.Name,
			"nominatedPod", nominatedPod.Name,
			"nominatedPriority", nominatedPodPriority,
			"currentPriority", currentPodPriority,
			"gpuCount", nominatedAllocReq.Count,
			"reservedTflopsTotal", nominatedTflopsTotal.String(),
			"reservedVramTotal", nominatedVramTotal.String())
	}

	// Compose the current request before applying reservations. For shared
	// nominated pods this is the only reliable way to account for the request:
	// GetGPUResource restores the original request from the legacy annotation
	// backup, so the patched full-card values are deliberately not visible here.
	currentAllocReq, _, err := s.allocator.ComposeAllocationRequest(pod)
	if err != nil {
		return fwk.NewStatus(fwk.Error, "failed to compose allocation request: "+err.Error())
	}

	// Remove the whole GPUs reserved for nominated shared pods from this
	// scheduling cycle's candidate list. This also affects Reserve, which uses
	// candidateGPUs to choose the final GPU names. If the nominated pod already has
	// concrete GPU names, reserve those names; otherwise use the same scoring
	// order as normal GPU selection. The latter is conservative for mixed GPU
	// nodes, but prevents a lower-priority pod from racing the nominated pod.
	if len(sharedReservations) > 0 {
		remainingGPUs, reservedCount := reserveNominatedSharedGPUsWithMatcher(
			availableGPUs, sharedReservations, schedulingData.ScoringStrategy,
			s.sharedReservationGPUCompatible)
		if currentAllocReq.Count > uint(len(remainingGPUs)) {
			return fwk.NewStatus(fwk.Unschedulable,
				fmt.Sprintf("GPU resources reserved for nominated shared pods on node %s (reserved %d whole GPUs)", nodeName, reservedCount))
		}
		schedulingData.NodeGPUsAfterNominatedReservation.Store(nodeName, remainingGPUs)
		availableGPUs = remainingGPUs
		s.logger.V(4).Info("Reserved whole GPUs for nominated shared pods",
			"node", nodeName,
			"currentPod", pod.Name,
			"reservedGPUCount", reservedCount,
			"remainingGPUCount", len(remainingGPUs))
	}

	// Calculate total available GPU resources after whole-card reservations.
	totalAvailableTflops := resource.Quantity{}
	totalAvailableVram := resource.Quantity{}
	for _, gpu := range availableGPUs {
		if gpu.Status.Available != nil {
			totalAvailableTflops.Add(gpu.Status.Available.Tflops)
			totalAvailableVram.Add(gpu.Status.Available.Vram)
		}
	}

	// If no resources need to be reserved, allow scheduling
	if len(sharedReservations) == 0 && reservedTflops.IsZero() && reservedVram.IsZero() {
		return fwk.NewStatus(fwk.Success, "")
	}

	// Check if there are enough resources after reservation
	remainingTflops := totalAvailableTflops.DeepCopy()
	remainingVram := totalAvailableVram.DeepCopy()
	remainingTflops.Sub(reservedTflops)
	remainingVram.Sub(reservedVram)

	// Handle both Tflops and ComputePercent (use GPU capacity to convert)
	// IMPORTANT: Calculate total resources needed for multi-GPU pods
	var currentTflopsPerGPU *resource.Quantity
	if len(availableGPUs) > 0 && availableGPUs[0].Status.Capacity != nil {
		currentTflopsPerGPU = utils.GetActualTflops(availableGPUs[0].Status.Capacity.Tflops, currentAllocReq.Request)
	}
	if currentTflopsPerGPU == nil {
		currentTflopsPerGPU = &currentAllocReq.Request.Tflops
	}

	currentTflopsTotal := currentTflopsPerGPU.DeepCopy()
	currentTflopsTotal.Mul(int64(currentAllocReq.Count))
	currentVramTotal := currentAllocReq.Request.Vram.DeepCopy()
	currentVramTotal.Mul(int64(currentAllocReq.Count))

	// Check if remaining resources are sufficient
	if remainingTflops.Cmp(currentTflopsTotal) < 0 ||
		remainingVram.Cmp(currentVramTotal) < 0 {
		s.logger.V(4).Info("Insufficient GPU resources after reserving for nominated pods",
			"currentPod", pod.Name,
			"node", nodeName,
			"currentPriority", currentPodPriority,
			"totalAvailableTflops", totalAvailableTflops.String(),
			"totalAvailableVram", totalAvailableVram.String(),
			"reservedTflops", reservedTflops.String(),
			"reservedVram", reservedVram.String(),
			"requiredTflops", currentTflopsTotal.String(),
			"requiredVram", currentVramTotal.String(),
			"currentGPUCount", currentAllocReq.Count)
		return fwk.NewStatus(fwk.Unschedulable,
			fmt.Sprintf("GPU resources reserved for nominated pods on node %s", nodeName))
	}

	return fwk.NewStatus(fwk.Success, "")
}

// reserveNominatedSharedGPUs removes candidate GPUs that a nominated shared
// allocation may claim. A nominated pod usually has no GPU-device-ids yet, so
// its whole-GPU reservation is represented by the same candidate ordering used
// by normal placement. If it already has concrete GPU names, those names are
// preferred. Only GPUs present in the current pod's candidate set are removed;
// a nominated GPU outside that set cannot be selected by the current pod.
func reserveNominatedSharedGPUs(candidates []*tfv1.GPU, reservations []*tfv1.AllocRequest, strategy gpuallocator.Strategy) ([]*tfv1.GPU, uint) {
	return reserveNominatedSharedGPUsWithMatcher(candidates, reservations, strategy,
		func(*tfv1.GPU, *tfv1.AllocRequest) bool { return true })
}

func reserveNominatedSharedGPUsWithMatcher(
	candidates []*tfv1.GPU,
	reservations []*tfv1.AllocRequest,
	strategy gpuallocator.Strategy,
	compatible func(*tfv1.GPU, *tfv1.AllocRequest) bool,
) ([]*tfv1.GPU, uint) {
	if len(candidates) == 0 || len(reservations) == 0 {
		return candidates, 0
	}

	ordered := slices.Clone(candidates)
	slices.SortStableFunc(ordered, func(a, b *tfv1.GPU) int {
		if strategy != nil {
			if scoreDiff := strategy.Score(b, false) - strategy.Score(a, false); scoreDiff != 0 {
				return scoreDiff
			}
		}
		return strings.Compare(a.Name, b.Name)
	})

	candidateByName := make(map[string]struct{}, len(candidates))
	for _, gpu := range candidates {
		if gpu != nil {
			candidateByName[gpu.Name] = struct{}{}
		}
	}
	reservedNames := make(map[string]struct{}, len(candidates))

	reserve := func(name string) bool {
		if _, exists := candidateByName[name]; !exists {
			return false
		}
		if _, exists := reservedNames[name]; exists {
			return false
		}
		reservedNames[name] = struct{}{}
		return true
	}

	for _, request := range reservations {
		if request == nil || request.Count == 0 {
			continue
		}

		reservedForRequest := uint(0)
		for _, gpuName := range request.GPUNames {
			if reservedForRequest >= request.Count {
				break
			}
			for _, gpu := range candidates {
				if gpu.Name == gpuName && compatible(gpu, request) && reserve(gpuName) {
					reservedForRequest++
					break
				}
			}
		}

		// A nominated pod normally has no concrete GPU names. In that case,
		// reserve the same number of candidates that normal placement could
		// select. This is deliberately conservative while victims terminate.
		for _, gpu := range ordered {
			if reservedForRequest >= request.Count {
				break
			}
			if compatible(gpu, request) && reserve(gpu.Name) {
				reservedForRequest++
			}
		}
	}

	remaining := make([]*tfv1.GPU, 0, len(candidates)-len(reservedNames))
	for _, gpu := range candidates {
		if _, reserved := reservedNames[gpu.Name]; !reserved {
			remaining = append(remaining, gpu)
		}
	}
	return remaining, uint(len(reservedNames))
}

func (s *GPUFit) sharedReservationGPUCompatible(gpu *tfv1.GPU, request *tfv1.AllocRequest) bool {
	if gpu == nil || request == nil || !s.allocator.IsGPUIsolationCompatible(gpu, request.Isolation) {
		return false
	}
	if request.PoolName != "" && gpu.Labels[constants.GpuPoolKey] != request.PoolName {
		return false
	}
	if request.GPUModel != "" && gpu.Status.GPUModel != request.GPUModel {
		return false
	}
	if request.GPUVendor != "" && gpu.Status.Vendor != request.GPUVendor {
		return false
	}
	if len(request.GPUIndices) > 0 && (gpu.Status.Index == nil || !slices.Contains(request.GPUIndices, *gpu.Status.Index)) {
		return false
	}
	return true
}

func shouldReserveForNominatedPod(currentPod, nominatedPod *v1.Pod) bool {
	currentPriority := int32(0)
	if currentPod.Spec.Priority != nil {
		currentPriority = *currentPod.Spec.Priority
	}
	nominatedPriority := int32(0)
	if nominatedPod.Spec.Priority != nil {
		nominatedPriority = *nominatedPod.Spec.Priority
	}

	if nominatedPriority > currentPriority {
		return true
	}
	if nominatedPriority != currentPriority {
		return false
	}

	currentGroup := currentPod.Annotations[constants.GangGroupKeyAnnotation]
	nominatedGroup := nominatedPod.Annotations[constants.GangGroupKeyAnnotation]
	return currentGroup != "" && currentGroup == nominatedGroup
}

func (s *GPUFit) Score(
	ctx context.Context,
	state fwk.CycleState,
	pod *v1.Pod,
	nodeInfo fwk.NodeInfo,
) (int64, *fwk.Status) {
	// Skip non tensor-fusion mode scheduling
	if !utils.IsTensorFusionWorker(pod) {
		return 0, fwk.NewStatus(fwk.Success, "")
	}

	if state == nil {
		return 0, fwk.NewStatus(fwk.Error, "invalid schedule state")
	}
	filterResult, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		return 0, fwk.NewStatus(fwk.Error, err.Error())
	}
	scheduledState := filterResult.(*GPUSchedulingStateData)
	gpuScoreMap, ok := scheduledState.ValidNodeGPUScore[nodeInfo.Node().Name]
	if !ok {
		return 0, fwk.NewStatus(fwk.Unschedulable, "not valid node")
	}
	// Prefer nodes where this pod's index is not already occupied by another
	// Pending pod. Returning 0 lowers the node's rank without rejecting it
	// (avoiding Unschedulable / spurious autoscaler scale-up on single-node pools).
	traits := nodeScoreTraits{reservedCapacity: utils.IsReservedCapacityNode(nodeInfo.Node().Labels)}
	if s.indexAllocator != nil {
		if index, err := utils.ParsePodIndexResourceClaim(pod); err == nil &&
			s.indexAllocator.IsNodeIndexOccupiedByOther(pod, nodeInfo.Node().Name, index) {
			traits.indexOccupied = true
			scheduledState.nodeScoreTraits.Store(nodeInfo.Node().Name, traits)
			return 0, nil
		}
	}
	scheduledState.nodeScoreTraits.Store(nodeInfo.Node().Name, traits)
	// normalize to 0-100, when node has more GPUs but filtered out,
	// should consider it as 100 when strategy is compact_first, and consider as 0 when is low_load_first
	sum := 0
	for _, score := range gpuScoreMap {
		sum += score
	}

	notMatchingGPUScoreMap, ok := scheduledState.ValidNodeNotMatchingGPUScore[nodeInfo.Node().Name]
	if ok {
		for _, score := range notMatchingGPUScoreMap {
			sum += score
		}
	}
	return int64(sum / (len(gpuScoreMap) + len(notMatchingGPUScoreMap))), nil
}

func (s *GPUFit) ScoreExtensions() fwk.ScoreExtensions {
	return s
}

// Scores of a scheduling cycle whose feasible nodes are a mix of reserved
// capacity and other nodes. A reserved node gets reservedCapacityScoreBase plus
// half of its placement score, a node of another kind a tenth of its placement
// score. The gap between the two kinds is therefore at least 40 points before
// the plugin weight, which the scores of other plugins (image locality,
// balanced allocation) do not close by accident, while placement still orders
// the reserved nodes among themselves. The order of the other nodes hardly
// matters here: when no reserved node is feasible, the scores are not touched.
const (
	reservedCapacityScoreBase      = fwk.MaxScore / 2
	reservedCapacityScoreDivisor   = 2
	otherCapacityTypesScoreDivisor = 10
)

// NormalizeScore makes nodes on reserved capacity rank above the others.
//
// Reserved capacity is paid for whether it is used or not, while an on-demand
// or spot node costs money only as long as it exists. Placing a Pod on a
// reserved node whenever it fits there keeps the other nodes draining, so that
// the compaction controller can give them back.
//
// It only acts when the scored nodes are a mix of reserved and other nodes.
// With no reserved node, or nothing but reserved nodes, the scores are left
// exactly as Score returned them.
func (s *GPUFit) NormalizeScore(_ context.Context, state fwk.CycleState, pod *v1.Pod, scores fwk.NodeScoreList) *fwk.Status {
	if !s.cfg.GetPreferReservedCapacity() || state == nil || !utils.IsTensorFusionWorker(pod) {
		return nil
	}
	filterResult, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		return nil
	}
	scheduledState, ok := filterResult.(*GPUSchedulingStateData)
	if !ok {
		return nil
	}

	traits := make([]nodeScoreTraits, len(scores))
	hasReserved, hasOther := false, false
	for i := range scores {
		if value, ok := scheduledState.nodeScoreTraits.Load(scores[i].Name); ok {
			traits[i] = value.(nodeScoreTraits)
		}
		switch {
		case traits[i].indexOccupied:
			// Ranked last whatever its capacity type; it is no reason to
			// rescale the scores of the other nodes.
		case traits[i].reservedCapacity:
			hasReserved = true
		default:
			hasOther = true
		}
	}
	if !hasReserved || !hasOther {
		return nil
	}
	for i := range scores {
		if traits[i].indexOccupied {
			scores[i].Score = fwk.MinScore
			continue
		}
		placement := min(max(scores[i].Score, fwk.MinScore), fwk.MaxScore)
		if traits[i].reservedCapacity {
			scores[i].Score = reservedCapacityScoreBase + placement/reservedCapacityScoreDivisor
		} else {
			scores[i].Score = placement / otherCapacityTypesScoreDivisor
		}
	}
	return nil
}

func (s *GPUFit) Reserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	if !utils.IsTensorFusionWorker(pod) {
		return fwk.NewStatus(fwk.Success, "skip for non tensor-fusion mode")
	}

	s.logger.Info("Reserving pod for GPU resources", "pod", pod.Name, "node", nodeName)
	allocRequest, err := state.Read(CycleStateAllocateRequest)
	if err != nil {
		return fwk.NewStatus(fwk.Error, err.Error())
	}

	schedulingResultRaw, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		return fwk.NewStatus(fwk.Error, err.Error())
	}

	// set final GPUs and try update GPU allocator cache
	schedulingResult := schedulingResultRaw.(*GPUSchedulingStateData)
	validGPUs, ok := schedulingResult.candidateGPUs(nodeName)
	if !ok {
		return fwk.NewStatus(fwk.Unschedulable, "not valid node")
	}

	// find top N score GPUs in this node
	neededGPUs := allocRequest.(*tfv1.AllocRequest).Count

	// Try to use topology-aware GPU selection from GPUNetworkTopologyAware plugin.
	// If the topology plugin produced a BestGPUIds for this node, prefer it.
	// The plan is built in PreFilter, before Filter reserves whole GPUs for
	// nominated shared pods, so drop it when it picked a reserved GPU.
	if topoGPUs := s.tryGetTopologyBestGPUs(state, nodeName, neededGPUs); len(topoGPUs) > 0 && containsAllGPUs(validGPUs, topoGPUs) {
		schedulingResult.FinalGPUs = topoGPUs
	} else if neededGPUs == uint(len(validGPUs)) {
		// when needed GPUs equals to valid GPUs, just return all GPUs on this node
		schedulingResult.FinalGPUs = lo.Map(validGPUs, func(gpu *tfv1.GPU, _ int) string {
			return gpu.Name
		})
	} else if neededGPUs < uint(len(validGPUs)) {
		// try scoring GPU from single node level
		// Future: consider NUMA topology on one node when neededGPUs > 1
		gpuScoreEntries := make([]lo.Entry[string, int], 0, len(validGPUs))
		for _, gpu := range validGPUs {
			score := schedulingResult.ScoringStrategy.Score(gpu, false)
			gpuScoreEntries = append(gpuScoreEntries, lo.Entry[string, int]{Key: gpu.Name, Value: score})
		}
		slices.SortFunc(gpuScoreEntries, func(i, j lo.Entry[string, int]) int {
			return j.Value - i.Value
		})
		schedulingResult.FinalGPUs = lo.Map(gpuScoreEntries[:neededGPUs], func(entry lo.Entry[string, int], _ int) string {
			return entry.Key
		})
	} else {
		return fwk.NewStatus(fwk.Error, "not enough GPUs on nominated node:"+nodeName)
	}

	// Reserve only creates an assumed allocation. The real GPU/quota mutation happens in PostBind.
	allocReq := allocRequest.(*tfv1.AllocRequest)
	err = s.allocator.Assume(
		schedulingResult.FinalGPUs,
		allocReq,
	)
	if err != nil {
		return fwk.NewStatus(fwk.Error, err.Error())
	}

	return fwk.NewStatus(fwk.Success, "")
}

func containsAllGPUs(gpus []*tfv1.GPU, names []string) bool {
	for _, name := range names {
		if !slices.ContainsFunc(gpus, func(gpu *tfv1.GPU) bool { return gpu.Name == name }) {
			return false
		}
	}
	return true
}

// topologyBestGPUProvider is satisfied by gputopo.GPUTopologyStateData.
// Defined here to avoid a circular import between gpuresources and gputopo.
type topologyBestGPUProvider interface {
	GetBestGPUIds(nodeName string) []string
}

// tryGetTopologyBestGPUs reads the topology plan from CycleState and returns
// the BestGPUIds for the given node if available and valid.
// Returns nil if topology data is not available, allowing fallback to default logic.
func (s *GPUFit) tryGetTopologyBestGPUs(state fwk.CycleState, nodeName string, neededGPUs uint) []string {
	// Key must match gputopo.CycleStateGPUTopologyResult
	topoStateRaw, err := state.Read("gpuTopologyResult")
	if err != nil {
		return nil
	}
	provider, ok := topoStateRaw.(topologyBestGPUProvider)
	if !ok {
		return nil
	}
	bestGPUs := provider.GetBestGPUIds(nodeName)
	if len(bestGPUs) == 0 || uint(len(bestGPUs)) != neededGPUs {
		return nil
	}
	return bestGPUs
}

// PostFilter is the strict-gang failure handler. It should run only after
// recovery PostFilter plugins (notably DefaultPreemption) have had a chance to
// rescue the pod. Current scheduler configs list only GPUResourcesFit in the
// regular postFilter extension point and rely on DefaultPreemption from the
// default MultiPoint set. Kubernetes expands MultiPoint-only plugins before
// regular-only plugins for the same extension point, so preemption gets first
// try; only then do we give up the whole gang.
//
// Behavior:
//   - Non-TensorFusion or non-gang pods: return Unschedulable, no group action.
//   - Strict-gang pods that no other plugin could rescue: invalidate the
//     gang cycle, reject all currently-waiting peers, install a group
//     backoff, and return Unschedulable. Peers fail fast instead of timing
//     out at Permit.
func (s *GPUFit) PostFilter(ctx context.Context, _ fwk.CycleState, pod *v1.Pod, _ fwk.NodeToStatusReader) (*fwk.PostFilterResult, *fwk.Status) {
	if !utils.IsTensorFusionWorker(pod) {
		return nil, fwk.NewStatus(fwk.Unschedulable, "skip non-tensor-fusion pod")
	}
	if s.gangManager == nil {
		return nil, fwk.NewStatus(fwk.Unschedulable, "gang manager not initialized")
	}
	config := s.gangManager.ParseGangConfig(pod)
	if !config.Enabled {
		// Non-gang TensorFusion pod — nothing to do at the group level; let the
		// framework continue with default unschedulable handling.
		return nil, fwk.NewStatus(fwk.Unschedulable, "non-gang pod, no group action")
	}
	if pod.Status.NominatedNodeName != "" {
		return nil, fwk.NewStatus(fwk.Unschedulable,
			fmt.Sprintf("gang member is waiting for preemption on nominated node %s", pod.Status.NominatedNodeName))
	}

	// Distinguish PreFilter-stage failure (peers not yet present → transient,
	// peers may still arrive) from Filter-stage failure (no candidate nodes →
	// real, strict-reject the whole group). When the gang has fewer active
	// peers than RequiredMembers, the PostFilter trigger almost certainly
	// came from the PreFilter cardinality check — group rejection here would
	// cascade-reject on every member's first attempt before peers finish
	// landing in the cache.
	if !s.gangManager.QuorumReachable(pod) {
		return nil, fwk.NewStatus(fwk.Unschedulable,
			fmt.Sprintf("gang %s peers not yet reachable; deferring strict reject", config.GroupKey))
	}

	s.gangManager.RejectGroupOnUnschedulable(ctx, pod)
	s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeWarning, "GangStrictRejected",
		"Gang strict-rejected", "Gang group %s rejected because member %s could not be scheduled", config.GroupKey, pod.Name)
	return nil, fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("gang group %s rejected: member unschedulable", config.GroupKey))
}

// Permit implements gang scheduling and node-level pod index serialization so a
// Pod never reaches Bind while another Pending Pod occupies the same index on
// the target node.
func (s *GPUFit) Permit(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (*fwk.Status, time.Duration) {
	if !utils.IsTensorFusionWorker(pod) {
		return fwk.NewStatus(fwk.Success, "skip for non tensor-fusion mode"), 0
	}

	schedulingResultRaw, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		return fwk.NewStatus(fwk.Error, "failed to read scheduling result: "+err.Error()), 0
	}
	schedulingResult := schedulingResultRaw.(*GPUSchedulingStateData)

	if s.gangManager != nil {
		// Get alloc request for gang info
		allocRequestRaw, err := state.Read(CycleStateAllocateRequest)
		if err != nil {
			return fwk.NewStatus(fwk.Error, "failed to read alloc request: "+err.Error()), 0
		}
		allocReq := allocRequestRaw.(*tfv1.AllocRequest)

		// Call gang manager Permit
		status, waitTime, waitingInfo := s.gangManager.Permit(ctx, pod, nodeName, allocReq)
		gangConfig := s.gangManager.ParseGangConfig(pod)

		if waitingInfo != nil {
			s.logger.Info("Permit stage: checking gang scheduling", "pod", pod.Name, "node", nodeName, "group", gangConfig.GroupKey)
		}

		// Store waiting info in state for later use (e.g., Unreserve)
		schedulingResult.GangWaitingInfo = waitingInfo
		state.Write(CycleStateGPUSchedulingResult, schedulingResult)

		switch status {
		case gang.PermitAllow:
			if waitingInfo != nil {
				s.logger.Info("Gang scheduling: all members ready, proceeding", "pod", pod.Name, "group", gangConfig.GroupKey)
				s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeNormal, gang.EventReasonGangScheduled,
					"Gang scheduling complete", "All gang members ready for group %s", gangConfig.GroupKey)
				return fwk.NewStatus(fwk.Success, "gang scheduling complete"), 0
			}
			// Gang scheduling not enabled for this Pod; fall through to index Permit check.

		case gang.PermitWait:
			s.logger.Info("Gang scheduling: waiting for members", "pod", pod.Name, "group", gangConfig.GroupKey, "waitTime", waitTime)
			s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeNormal, gang.EventReasonGangWaiting,
				"Waiting for gang members", "Waiting for other members in group %s", gangConfig.GroupKey)
			return fwk.NewStatus(fwk.Wait, "waiting for gang members"), waitTime

		case gang.PermitReject:
			s.logger.Info("Gang scheduling: rejected (timeout or insufficient members)", "pod", pod.Name, "group", gangConfig.GroupKey)
			s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeWarning, gang.EventReasonGangTimeout,
				"Gang scheduling timeout", "Gang scheduling timeout for group %s", gangConfig.GroupKey)
			return fwk.NewStatus(fwk.Unschedulable, "gang scheduling timeout"), 0

		default:
			return fwk.NewStatus(fwk.Error, "unknown permit status"), 0
		}
	}

	return s.permitPodIndex(pod, nodeName, schedulingResult)
}

func recordPodIndexState(schedulingResult *GPUSchedulingStateData, nodeName string, index int, occupied bool) {
	if schedulingResult == nil {
		return
	}
	schedulingResult.IndexNodeName = nodeName
	schedulingResult.IndexValue = index
	schedulingResult.IndexOccupied = occupied
}

func (s *GPUFit) releaseOccupiedIndex(schedulingResult *GPUSchedulingStateData, pod *v1.Pod) {
	if s.indexAllocator == nil {
		return
	}
	s.indexAllocator.RemoveNodeIndexQueueForPod(client.ObjectKeyFromObject(pod))
	if schedulingResult != nil {
		schedulingResult.IndexOccupied = false
	}
}

func (s *GPUFit) permitPodIndex(
	pod *v1.Pod, nodeName string, schedulingResult *GPUSchedulingStateData,
) (*fwk.Status, time.Duration) {
	if s.indexAllocator == nil {
		return fwk.NewStatus(fwk.Success, "index allocator not configured"), 0
	}
	// Avoid blocking the synchronous scheduling cycle before initial index sync
	// completes; PreBind runs in the async binding goroutine and enforces the lock.
	if !s.indexAllocator.IsReady() {
		return fwk.NewStatus(fwk.Success, "index allocator not ready yet"), 0
	}
	index, err := utils.ParsePodIndexResourceClaim(pod)
	if err != nil {
		// Let PreBind report the malformed index claim.
		return fwk.NewStatus(fwk.Success, ""), 0
	}
	if s.indexAllocator.TryOccupyNodeIndex(pod, nodeName, index) {
		recordPodIndexState(schedulingResult, nodeName, index, true)
		return fwk.NewStatus(fwk.Success, ""), 0
	}

	key := nodeIndexKey{nodeName: nodeName, index: index}
	s.registerIndexWaiter(key, pod.UID)
	// Re-check after registration to close the race with a concurrent release.
	if s.indexAllocator.TryOccupyNodeIndex(pod, nodeName, index) {
		s.removeIndexWaiter(key, pod.UID)
		recordPodIndexState(schedulingResult, nodeName, index, true)
		return fwk.NewStatus(fwk.Success, ""), 0
	}

	recordPodIndexState(schedulingResult, nodeName, index, false)
	s.logger.Info("Permit stage: waiting for pod index to become free on node",
		"pod", pod.Name, "node", nodeName, "index", index)
	if s.fh != nil && s.fh.EventRecorder() != nil {
		s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeNormal, EventReasonPodIndexWaiting,
			"Waiting for pod index on node",
			"Index %d is currently occupied by another Pending Pod on node %s", index, nodeName)
	}
	return fwk.NewStatus(fwk.Wait, fmt.Sprintf("waiting for pod index %d on node %s", index, nodeName)), indexPermitWaitTimeout
}

func (s *GPUFit) registerIndexWaiter(key nodeIndexKey, uid types.UID) {
	s.indexWaitMu.Lock()
	defer s.indexWaitMu.Unlock()
	if s.indexWaiters == nil {
		s.indexWaiters = make(map[nodeIndexKey][]types.UID)
	}
	if !slices.Contains(s.indexWaiters[key], uid) {
		s.indexWaiters[key] = append(s.indexWaiters[key], uid)
	}
}

func (s *GPUFit) removeIndexWaiter(key nodeIndexKey, uid types.UID) {
	s.indexWaitMu.Lock()
	defer s.indexWaitMu.Unlock()
	waiters := s.indexWaiters[key]
	if len(waiters) == 0 {
		return
	}
	filtered := slices.DeleteFunc(waiters, func(id types.UID) bool { return id == uid })
	if len(filtered) == 0 {
		delete(s.indexWaiters, key)
	} else {
		s.indexWaiters[key] = filtered
	}
}

func (s *GPUFit) onNodeIndexReleased(nodeName string, index int) {
	if s.fh == nil {
		return
	}
	key := nodeIndexKey{nodeName: nodeName, index: index}
	if s.tryWakeOneIndexWaiter(key) {
		return
	}
	// A pod may have registered as a waiter just before returning Wait from Permit,
	// so framework.GetWaitingPod(uid) can briefly return nil until the framework
	// inserts it into waitingPods. Retry briefly while waiters remain registered.
	s.indexWaitMu.Lock()
	hasWaiters := len(s.indexWaiters[key]) > 0
	s.indexWaitMu.Unlock()
	if !hasWaiters {
		return
	}
	go func() {
		for _, delay := range []time.Duration{20 * time.Millisecond, 50 * time.Millisecond, 100 * time.Millisecond, 200 * time.Millisecond} {
			timer := time.NewTimer(delay)
			select {
			case <-s.ctx.Done():
				timer.Stop()
				return
			case <-timer.C:
			}
			if s.tryWakeOneIndexWaiter(key) {
				return
			}
			s.indexWaitMu.Lock()
			stillWaiting := len(s.indexWaiters[key]) > 0
			s.indexWaitMu.Unlock()
			if !stillWaiting {
				return
			}
		}
	}()
}

// tryWakeOneIndexWaiter wakes the first registered waiter that the scheduler
// framework has already placed in waitingPods. Waiters not yet visible to
// GetWaitingPod are kept registered so a short retry (or Unreserve cleanup)
// does not drop an in-flight Permit return.
func (s *GPUFit) tryWakeOneIndexWaiter(key nodeIndexKey) bool {
	s.indexWaitMu.Lock()
	waiters := append([]types.UID(nil), s.indexWaiters[key]...)
	s.indexWaitMu.Unlock()

	for _, uid := range waiters {
		if wp := s.fh.GetWaitingPod(uid); wp != nil {
			s.removeIndexWaiter(key, uid)
			wp.Allow(Name)
			return true
		}
	}
	return false
}

// Unreserve is the framework's failure-path callback for any failure between
// Reserve and successful Bind. It releases all allocator state (assumed or
// committed) so the pod can re-enter scheduling cleanly.
func (s *GPUFit) Unreserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	if !utils.IsTensorFusionWorker(pod) {
		return
	}

	s.logger.Info("Un-reserving pod for GPU resources", "pod", pod.Name, "node", nodeName)

	if schedulingResultRaw, err := state.Read(CycleStateGPUSchedulingResult); err == nil {
		schedulingResult := schedulingResultRaw.(*GPUSchedulingStateData)
		if s.gangManager != nil && schedulingResult.GangWaitingInfo != nil {
			s.gangManager.Unreserve(ctx, pod)
		}
		if schedulingResult.IndexValue > 0 {
			s.removeIndexWaiter(nodeIndexKey{nodeName: schedulingResult.IndexNodeName, index: schedulingResult.IndexValue}, pod.UID)
		}
		if schedulingResult.IndexOccupied {
			s.releaseOccupiedIndex(schedulingResult, pod)
		}
	} else {
		s.logger.Error(err, "failed to read gpu scheduling result on unreserve", "pod", pod.Name)
	}

	if err := s.allocator.UnreserveOrRollback(string(pod.UID)); err != nil {
		s.logger.Error(err, "failed to release allocator state for pod", "pod", pod.Name)
	}
}

// PreBindPreFlight is a lightweight gate that tells the framework whether
// this plugin's PreBind should run for the pod. It does not mutate state.
func (s *GPUFit) PreBindPreFlight(_ context.Context, _ fwk.CycleState, pod *v1.Pod, _ string) (*fwk.PreBindPreFlightResult, *fwk.Status) {
	if !utils.IsTensorFusionWorker(pod) {
		return nil, fwk.NewStatus(fwk.Skip, "skip for non tensor-fusion mode")
	}
	return &fwk.PreBindPreFlightResult{}, fwk.NewStatus(fwk.Success, "")
}

// PreBind is the atomic critical section for GPU scheduling. It transitions
// the assumed reservation to a committed allocation and writes all GPU-related
// pod annotations. Either both succeed (and the framework proceeds to Bind),
// or this function rolls back the commit and returns fwk.Error so the framework
// calls Unreserve and the pod re-enters the queue. The invariant is: no pod
// reaches Bind without a valid gpu-device-ids annotation.
func (s *GPUFit) PreBind(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	if !utils.IsTensorFusionWorker(pod) {
		return fwk.NewStatus(fwk.Success, "skip for non tensor-fusion mode")
	}

	s.logger.Info("PreBinding pod for GPU resources", "pod", pod.Name, "node", nodeName)
	schedulingResultRaw, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		s.logger.Error(err, "failed to read gpu scheduling result", "pod", pod.Name)
		return fwk.NewStatus(fwk.Error, "read scheduling result: "+err.Error())
	}
	schedulingResult := schedulingResultRaw.(*GPUSchedulingStateData)
	finalGPUs := schedulingResult.FinalGPUs
	gpuIDs := strings.Join(finalGPUs, ",")

	// 1. Commit assumed → committed. Retry transient failures (brief lock
	// contention, concurrent reconcile). Commit's internal failure path already
	// clears assumed state on its own, so on commit failure we just return Error
	// and let the framework call Unreserve (which becomes a no-op).
	var commitErr error
	var committedGPUs []*tfv1.GPU
	for attempt := 0; attempt < 3; attempt++ {
		if committedGPUs, commitErr = s.allocator.Commit(string(pod.UID)); commitErr == nil {
			break
		}
		s.logger.Info("Commit retry", "pod", pod.Name, "attempt", attempt+1, "error", commitErr)
	}
	if commitErr != nil {
		s.logger.Error(commitErr, "failed to commit gpu allocation in PreBind", "pod", pod.Name, "node", nodeName)
		s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeWarning, "CommitFailed",
			"GPU allocation commit failed", "Commit failed for pod %s after retries: %v", pod.Name, commitErr)
		return fwk.NewStatus(fwk.Error, "commit failed: "+commitErr.Error())
	}

	// 2. Build and patch pod annotations. Any failure from here on must roll
	// back the just-committed allocation so the allocator and the pod stay in
	// sync (pod has no gpu-device-ids ⇒ allocator must release).
	index, err := utils.ParsePodIndexResourceClaim(pod)
	if err != nil {
		s.logger.Error(err, "failed to parse pod index annotation", "pod", pod.Name)
		_ = s.allocator.Rollback(string(pod.UID))
		return fwk.NewStatus(fwk.Error, "parse pod index: "+err.Error())
	}

	if !s.indexAllocator.TryOccupyNodeIndex(pod, nodeName, index) {
		// Never Bind a Pod without holding its node-level index lock: kubelet
		// calls DevicePlugin.Allocate immediately on Bind, and an overlapping
		// Pending occupant on the same index would risk cross-allocating GPUs.
		s.logger.Info("Pod index is occupied on node in PreBind, rolling back commit to retry",
			"pod", pod.Name, "node", nodeName, "index", index)
		s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeWarning, EventReasonPodIndexConflict,
			"Pod index occupied on node",
			"Index %d is currently occupied by another Pending Pod on node %s; retrying", index, nodeName)
		_ = s.allocator.Rollback(string(pod.UID))
		return fwk.NewStatus(fwk.Error, fmt.Sprintf("pod index %d is occupied on node %s", index, nodeName))
	}
	recordPodIndexState(schedulingResult, nodeName, index, true)

	patchAnnotations := map[string]any{
		constants.GPUDeviceIDsAnnotation: gpuIDs,
		constants.PodIndexAnnotation:     strconv.Itoa(index),
	}
	allocRequestRaw, allocRequestErr := state.Read(CycleStateAllocateRequest)
	if allocRequestErr == nil {
		allocRequest := allocRequestRaw.(*tfv1.AllocRequest)
		if allocRequest.Isolation == tfv1.IsolationModeHard &&
			!allocRequest.Limit.Tflops.IsZero() &&
			allocRequest.Limit.ComputePercent.IsZero() {
			percent, percentErr := effectiveHardSMPercent(allocRequest.Limit.Tflops, committedGPUs)
			if percentErr != nil {
				s.releaseOccupiedIndex(schedulingResult, pod)
				_ = s.allocator.Rollback(string(pod.UID))
				return fwk.NewStatus(fwk.Error, "calculate hard SM percent: "+percentErr.Error())
			}
			patchAnnotations[constants.EffectiveHardSMPercentAnnotation] = strconv.FormatUint(uint64(percent), 10)
		}
	}

	// Partition template annotation in partitioned mode.
	if allocRequestRaw, err := state.Read(CycleStateAllocateRequest); err == nil {
		allocRequest := allocRequestRaw.(*tfv1.AllocRequest)
		if allocRequest.Isolation == tfv1.IsolationModePartitioned && allocRequest.PartitionTemplateID != "" {
			patchAnnotations[constants.PartitionTemplateIDAnnotation] = allocRequest.PartitionTemplateID
		}
	}

	// Per-container GPU mapping if requested (best-effort; mapping errors are
	// logged but do not abort PreBind because the workload still works with
	// shared-GPU semantics).
	if pod.Annotations != nil {
		if containerGPUCountJSON, ok := pod.Annotations[constants.ContainerGPUCountAnnotation]; ok && containerGPUCountJSON != "" {
			containerGPUsJSON, mapErr := s.allocateGPUsToContainers(containerGPUCountJSON, finalGPUs)
			if mapErr != nil {
				s.logger.Error(mapErr, "failed to allocate GPUs to containers", "pod", pod.Name)
				s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeWarning, "ContainerGPUAllocationFailed",
					"Failed to allocate GPUs to containers", "Error: %v", mapErr)
			} else {
				patchAnnotations[constants.ContainerGPUsAnnotation] = containerGPUsJSON
			}
		}
	}

	// Keep whole-GPU shared allocations visible to older allocator versions
	// during a rollback. v1 reconstructs usage from the legacy resource
	// annotations and otherwise treats a shared pod with zero requests as idle.
	patchPod := pod.DeepCopy()
	if allocRequestRaw, err := state.Read(CycleStateAllocateRequest); err == nil {
		allocRequest := allocRequestRaw.(*tfv1.AllocRequest)
		if allocRequest.Isolation == tfv1.IsolationModeShared {
			if err := addSharedLegacyResourceAnnotations(patchAnnotations, pod, committedGPUs); err != nil {
				s.releaseOccupiedIndex(schedulingResult, pod)
				_ = s.allocator.Rollback(string(pod.UID))
				return fwk.NewStatus(fwk.Error, "prepare shared legacy resources: "+err.Error())
			}
		}
	}

	// Merge-patch deletions are idempotent if the API applied a previous
	// attempt but its response was lost. Preserve all unrelated annotations.
	patchBytes, err := json.Marshal(map[string]any{"metadata": map[string]any{"annotations": patchAnnotations}})
	if err != nil {
		s.logger.Error(err, "failed to marshal patch operations", "pod", pod.Name)
		s.releaseOccupiedIndex(schedulingResult, pod)
		_ = s.allocator.Rollback(string(pod.UID))
		return fwk.NewStatus(fwk.Error, "marshal patch: "+err.Error())
	}

	// The scheduler cache owns the Pod object passed to PreBind. The API
	// server returns the patched Pod from client.Patch; writing that response
	// back into the scheduler-owned object can replace its assumed NodeName
	// with the still-empty API value before Bind. Keep the response on a copy
	// so the cache retains the assumed pod state until the binding event.
	patchErr := retry.OnError(wait.Backoff{
		Duration: 1 * time.Second,
		Factor:   2,
		Jitter:   0.1,
		Steps:    3,
	}, func(err error) bool {
		return true
	}, func() error {
		return s.client.Patch(s.ctx, patchPod, client.RawPatch(types.MergePatchType, patchBytes))
	})
	if patchErr != nil {
		s.logger.Error(patchErr, "failed to patch pod annotations in PreBind", "pod", pod.Name)
		s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeWarning, "GPUDeviceAllocatedFailed",
			"Attach GPU device ID info failed", "Can not add GPU device IDs: "+gpuIDs)
		s.releaseOccupiedIndex(schedulingResult, pod)
		_ = s.allocator.Rollback(string(pod.UID))
		return fwk.NewStatus(fwk.Error, "patch pod annotations: "+patchErr.Error())
	}

	s.fh.EventRecorder().Eventf(pod, pod, v1.EventTypeNormal, "GPUDeviceAllocated",
		"Attach GPU device ID info", "Attach TensorFusion GPU device IDs to Pod: "+gpuIDs)
	return fwk.NewStatus(fwk.Success, "")
}

func addSharedLegacyResourceAnnotations(annotations map[string]any, pod *v1.Pod, gpus []*tfv1.GPU) error {
	updated := pod.DeepCopy()
	if err := utils.ApplySharedLegacyResources(updated, gpus); err != nil {
		return err
	}
	for key, value := range updated.Annotations {
		if oldValue, exists := pod.Annotations[key]; !exists || oldValue != value {
			annotations[key] = value
		}
	}
	annotations[constants.ComputeRequestAnnotation] = nil
	annotations[constants.ComputeLimitAnnotation] = nil
	return nil
}

// effectiveHardSMPercent is the share of the selected GPU that a TFLOPS limit
// amounts to. The capacity is the one the hypervisor published on the GPU
// resource, and the conversion is the one the hypervisor applies to the same
// capacity, so both sides always derive the same percentage.
func effectiveHardSMPercent(tflops resource.Quantity, gpus []*tfv1.GPU) (uint32, error) {
	if len(gpus) == 0 || gpus[0] == nil || gpus[0].Status.Capacity == nil ||
		gpus[0].Status.Capacity.Tflops.IsZero() {
		return 0, fmt.Errorf("selected GPU capacity is unavailable")
	}
	percent, ok := utils.TflopsToComputePercent(
		tflops.AsApproximateFloat64(), gpus[0].Status.Capacity.Tflops.AsApproximateFloat64(),
	)
	if !ok {
		return 0, fmt.Errorf("cannot convert %s TFLOPS to a share of GPU %s", tflops.String(), gpus[0].Name)
	}
	return percent, nil
}

// PostBind is intentionally minimal: by the time we reach here the pod is
// bound, the GPU allocation is committed, and the pod has all required
// annotations. Anything done here must not be load-bearing for scheduling
// correctness — only gang status, metrics, and observability belong.
func (s *GPUFit) PostBind(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	if !utils.IsTensorFusionWorker(pod) {
		return
	}

	schedulingResultRaw, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		s.logger.Error(err, "failed to read gpu scheduling result in PostBind", "pod", pod.Name)
		return
	}
	schedulingResult := schedulingResultRaw.(*GPUSchedulingStateData)

	if s.gangManager != nil && schedulingResult.GangWaitingInfo != nil {
		s.gangManager.MarkScheduled(pod)
	}

	// Fire allocator bind handlers (e.g. expander "Scheduled" event /
	// preSchedule removal) only now that Bind has actually succeeded. This
	// must happen in PostBind, not in PreBind's Commit, otherwise a PreBind
	// patch failure would emit a "scheduled" notification for a pod that we
	// subsequently rolled back.
	s.allocator.NotifyBound(string(pod.UID))

	s.logger.V(1).Info("PostBind completed", "pod", pod.Name, "node", nodeName)
}

func (s *GPUFit) EventsToRegister(_ context.Context) ([]fwk.ClusterEventWithHint, error) {
	// EventResource format must be: <plural-resource-name>.<version>.<group>
	// Example: gpus.v1.tensor-fusion.ai
	// The scheduler's eventhandlers.go will use DynInformerFactory to watch this resource
	gpuResource := fwk.EventResource("gpus.v1.tensor-fusion.ai")
	return []fwk.ClusterEventWithHint{
		{
			Event: fwk.ClusterEvent{
				Resource:   fwk.Pod,
				ActionType: fwk.Add,
			},
			QueueingHintFn: s.gangQueueingHint,
		},
		{
			Event: fwk.ClusterEvent{
				Resource:   gpuResource,
				ActionType: fwk.Add | fwk.Update,
			},
			QueueingHintFn: s.queueingHint,
		},
		{
			// Filter reads the node's tensor-fusion.ai/index_0 allocatable.
			Event: fwk.ClusterEvent{
				Resource:   fwk.Node,
				ActionType: fwk.UpdateNodeAllocatable,
			},
			QueueingHintFn: s.nodeQueueingHint,
		},
	}, nil
}

func (s *GPUFit) gangQueueingHint(logger klog.Logger, pod *v1.Pod, _, newObj any) (fwk.QueueingHint, error) {
	if !utils.IsTensorFusionWorker(pod) || s.gangManager == nil {
		return fwk.QueueSkip, nil
	}

	targetConfig := s.gangManager.ParseGangConfig(pod)
	if !targetConfig.Enabled {
		return fwk.QueueSkip, nil
	}

	addedPod, ok := newObj.(*v1.Pod)
	if !ok || addedPod == nil {
		logger.V(5).Info("Skip gang queue hint: event object is not a Pod", "pod", klog.KObj(pod))
		return fwk.QueueSkip, nil
	}

	if !utils.IsTensorFusionWorker(addedPod) {
		return fwk.QueueSkip, nil
	}

	addedConfig := s.gangManager.ParseGangConfig(addedPod)
	if !addedConfig.Enabled || addedConfig.GroupKey != targetConfig.GroupKey || addedPod.UID == pod.UID {
		s.logger.Info("Gang pod add did not requeue waiting pod",
			"pod", pod.Name,
			"addedPod", addedPod.Name,
			"targetGroup", targetConfig.GroupKey,
			"addedGroup", addedConfig.GroupKey,
			"samePod", addedPod.UID == pod.UID,
			"addedEnabled", addedConfig.Enabled)
		return fwk.QueueSkip, nil
	}

	s.logger.Info("Gang peer pod added, requeue waiting pod",
		"pod", pod.Name,
		"addedPod", addedPod.Name,
		"group", targetConfig.GroupKey)
	return fwk.Queue, nil
}

// convertToGPU converts an any to *tfv1.GPU, handling both typed and unstructured objects
func convertToGPU(obj any) (*tfv1.GPU, error) {
	if obj == nil {
		return nil, nil
	}

	// Try direct type assertion first (fastest path)
	if gpu, ok := obj.(*tfv1.GPU); ok {
		return gpu, nil
	}

	// Try to convert from unstructured.Unstructured using DefaultUnstructuredConverter
	if unstructuredObj, ok := obj.(*unstructured.Unstructured); ok {
		gpu := &tfv1.GPU{}
		if err := runtime.DefaultUnstructuredConverter.FromUnstructured(unstructuredObj.Object, gpu); err != nil {
			return nil, fmt.Errorf("failed to convert unstructured to GPU: %w", err)
		}
		return gpu, nil
	}
	return nil, fmt.Errorf("cannot convert %T to *tfv1.GPU", obj)
}

func (s *GPUFit) queueingHint(logger klog.Logger, pod *v1.Pod, oldObj, newObj any) (fwk.QueueingHint, error) {
	// Only process TensorFusion worker pods
	if !utils.IsTensorFusionWorker(pod) {
		return fwk.QueueSkip, nil
	}

	oldGPU, err := convertToGPU(oldObj)
	if err != nil {
		logger.V(5).Info("Failed to convert oldObj to GPU, skip", "pod", klog.KObj(pod), "error", err)
		return fwk.QueueSkip, nil
	}

	newGPU, err := convertToGPU(newObj)
	if err != nil {
		logger.V(5).Info("Failed to convert newObj to GPU, skip", "pod", klog.KObj(pod), "error", err)
		return fwk.QueueSkip, nil
	}

	// CRITICAL: For nominated pods (pods that won preemption), immediately requeue
	// when ANY GPU CR update happens on their nominated node.
	// This check MUST be BEFORE the resource increase check because:
	// 1. In preemption scenarios, another pod may have already allocated resources
	//    before the victim's resources are released
	// 2. This causes the net resource change to be zero or negative
	// 3. But the nominated pod should still be requeued because the preemption
	//    has been decided and resources will eventually be available
	if pod.Status.NominatedNodeName != "" && newGPU != nil {
		gpuNodeName := newGPU.Status.NodeSelector[constants.KubernetesHostNameLabel]
		if gpuNodeName == pod.Status.NominatedNodeName {
			logger.V(4).Info("GPU CR updated on nominated node, immediately requeue preempting pod",
				"pod", klog.KObj(pod),
				"nominatedNode", pod.Status.NominatedNodeName,
				"gpu", newGPU.Name)
			return fwk.Queue, nil
		}
	}

	if hint, handled := s.gpuUsableWakeupHint(logger, pod, oldGPU, newGPU); handled {
		if hint == fwk.Queue {
			s.wakeAfterAllocatorSync(pod, newGPU)
		}
		return hint, nil
	}

	// Calculate resource increase
	var increaseTflops, increaseVram resource.Quantity
	if oldGPU == nil && newGPU != nil {
		// Add event: use available resources as increase
		if newGPU.Status.Available != nil {
			increaseTflops = newGPU.Status.Available.Tflops.DeepCopy()
			increaseVram = newGPU.Status.Available.Vram.DeepCopy()
		}
	} else if oldGPU != nil && newGPU != nil {
		// Update event: calculate difference in available resources
		if oldGPU.Status.Available != nil && newGPU.Status.Available != nil {
			increaseTflops = newGPU.Status.Available.Tflops.DeepCopy()
			increaseVram = newGPU.Status.Available.Vram.DeepCopy()
			increaseTflops.Sub(oldGPU.Status.Available.Tflops)
			increaseVram.Sub(oldGPU.Status.Available.Vram)
		}
	}

	// If resource decreased, skip
	if increaseTflops.Cmp(resource.MustParse("0")) <= 0 && increaseVram.Cmp(resource.MustParse("0")) <= 0 {
		logger.V(4).Info("Resource decreased or unchanged, skip",
			"pod", klog.KObj(pod),
			"increaseTflops", increaseTflops.String(),
			"increaseVram", increaseVram.String())
		return fwk.QueueSkip, nil
	}
	// Compose allocation request for the pod passed in by scheduler framework
	allocRequest, _, err := utils.ComposeAllocationRequest(s.ctx, pod)
	if err != nil {
		logger.V(5).Info("Failed to compose allocation request for pod, skip",
			"pod", klog.KObj(pod), "error", err)
		return fwk.QueueSkip, nil
	}

	// A shared pod requests no TFLOPs or VRAM: it takes whole GPUs, so it can
	// run once a GPU is completely idle again. Comparing the increase with its
	// zero request would never requeue it, and it would wait for the periodic
	// flush of the unschedulable queue.
	if allocRequest.Isolation == tfv1.IsolationModeShared {
		idle, _ := filter.NewSharedWholeGPUFilter().Filter(s.ctx, allocRequest.WorkloadNameNamespace, []*tfv1.GPU{newGPU})
		if len(idle) == 0 {
			return fwk.QueueSkip, nil
		}
		logger.V(4).Info("GPU became idle, requeue unscheduled shared pod", "pod", klog.KObj(pod), "gpu", newGPU.Name)
		return fwk.Queue, nil
	}

	// Calculate total request for this pod (multiply by count for multi-GPU)
	// Handle both TFLOPs and ComputePercent (use GPU capacity to convert percent to absolute value)
	var gpuCapacity resource.Quantity
	if newGPU.Status.Capacity != nil {
		gpuCapacity = newGPU.Status.Capacity.Tflops
	}
	actualTflops := utils.GetActualTflops(gpuCapacity, allocRequest.Request)
	if actualTflops == nil {
		if !allocRequest.Request.ComputePercent.IsZero() {
			// ComputePercent cannot be converted without the GPU's capacity.
			logger.V(5).Info("Cannot determine pod TFLOPs requirement, skip", "pod", klog.KObj(pod))
			return fwk.QueueSkip, nil
		}
		// No compute request (a VRAM-only pod): only VRAM decides.
		actualTflops = &resource.Quantity{}
	}
	// Compare per-GPU request against this single GPU's resource increase.
	// The queueing hint fires once per GPU CR update, so we only need to check
	// whether this GPU could satisfy ONE allocation slot. Multi-GPU feasibility
	// is validated later in Filter/Reserve.
	perGPUVram := allocRequest.Request.Vram.DeepCopy()
	if increaseTflops.Cmp(*actualTflops) >= 0 && increaseVram.Cmp(perGPUVram) >= 0 {
		logger.V(4).Info("GPU resource increase sufficient for pod, requeue unscheduled pod",
			"pod", klog.KObj(pod),
			"increaseTflops", increaseTflops.String(),
			"increaseVram", increaseVram.String(),
			"podRequestTflops", actualTflops.String(),
			"podRequestVram", perGPUVram.String())
		return fwk.Queue, nil
	}

	return fwk.QueueSkip, nil
}

// gpuUsableWakeupHint handles the rare, strong wake-up signal of a GPU
// becoming usable by TensorFusion: it enters the Running phase (e.g. after
// hypervisor recovery), or an external device plugin that had it allocated
// hands it back (status.usedBy returns to tensor-fusion). Available resources
// may be unchanged across either transition, so the available-increase path
// in queueingHint would otherwise miss it and leave the pod stuck until the
// 5-minute unschedulable queue flush. We accept the false-positive cost of one
// wasted scheduling cycle in exchange for a guaranteed wake-up.
//
// Race-free pre-check: only wake pods in the same pool as the GPU. An empty
// podPool would fail in ComposeAllocationRequest anyway; an empty gpuPool
// means the GPU has not been claimed by any pool. Both sides must be set and
// equal. This check never touches the allocator, so it cannot reintroduce an
// informer race.
//
// Returns (hint, handled). When handled is false the caller should continue
// with the resource-increase path.
func (s *GPUFit) gpuUsableWakeupHint(
	logger klog.Logger,
	pod *v1.Pod,
	oldGPU, newGPU *tfv1.GPU,
) (fwk.QueueingHint, bool) {
	if !gpuUsableByTensorFusion(newGPU) || gpuUsableByTensorFusion(oldGPU) {
		return fwk.QueueSkip, false
	}

	podPool := ""
	if pod.Annotations != nil {
		podPool = pod.Annotations[constants.GpuPoolKey]
	}
	gpuPool := ""
	if newGPU.Labels != nil {
		gpuPool = newGPU.Labels[constants.GpuPoolKey]
	}
	if podPool == "" || gpuPool == "" || podPool != gpuPool {
		logger.V(4).Info("GPU became usable but pool does not match, skip",
			"pod", klog.KObj(pod), "gpu", newGPU.Name,
			"podPool", podPool, "gpuPool", gpuPool)
		return fwk.QueueSkip, true
	}
	oldPhase, oldUsedBy := tfv1.TensorFusionGPUPhase(""), tfv1.UsedBySystem("")
	if oldGPU != nil {
		oldPhase, oldUsedBy = oldGPU.Status.Phase, oldGPU.Status.UsedBy
	}
	logger.Info("GPU became usable, requeue unscheduled pod",
		"pod", klog.KObj(pod), "gpu", newGPU.Name, "oldPhase", oldPhase, "oldUsedBy", oldUsedBy,
		"pool", gpuPool)
	return fwk.Queue, true
}

// gpuUsableByTensorFusion is what the allocator's phase filter requires of a
// GPU before anything else: Running, and not allocated by an external device
// plugin.
func gpuUsableByTensorFusion(gpu *tfv1.GPU) bool {
	return gpu != nil && gpu.Status.Phase == tfv1.TensorFusionGPUPhaseRunning &&
		(gpu.Status.UsedBy == "" || gpu.Status.UsedBy == tfv1.UsedByTensorFusion)
}

// allocateGPUsToContainers allocates GPUs to containers based on their requirements
// Returns JSON string: {"containerName1": ["gpu-id1", "gpu-id2"], "containerName2": ["gpu-id3"]}
// By default (without this allocation), all containers share the same GPUs
// When per-container allocation is needed, each container gets its specific GPU IDs
func (s *GPUFit) allocateGPUsToContainers(containerGPUCountJSON string, gpuIDs []string) (string, error) {
	// Parse container GPU count from annotation
	var containerGPUCounts map[string]int
	if err := json.Unmarshal([]byte(containerGPUCountJSON), &containerGPUCounts); err != nil {
		return "", fmt.Errorf("failed to parse container GPU counts: %w", err)
	}

	// Allocate GPUs to containers
	containerAllocation := make(map[string][]string)
	gpuIndex := 0

	// Sort container names for deterministic allocation
	containerNames := make([]string, 0, len(containerGPUCounts))
	for name := range containerGPUCounts {
		containerNames = append(containerNames, name)
	}
	sort.Strings(containerNames)

	for _, containerName := range containerNames {
		count := containerGPUCounts[containerName]
		if count < 0 {
			return "", fmt.Errorf("invalid GPU count: must be non-negative")
		}
		if gpuIndex+count > len(gpuIDs) {
			return "", fmt.Errorf("not enough GPUs: need %d more for container %s", count, containerName)
		}
		containerAllocation[containerName] = gpuIDs[gpuIndex : gpuIndex+count]
		gpuIndex += count
	}

	// Marshal to JSON
	allocationJSON, err := json.Marshal(containerAllocation)
	if err != nil {
		return "", fmt.Errorf("failed to marshal container allocation: %w", err)
	}

	return string(allocationJSON), nil
}

// validatePreemption validates GPU-specific preemption constraints in Filter phase.
// This is called when Kubernetes DefaultPreemption plugin runs PostFilter, selects victims,
// and then re-runs Filter with victims removed (via RemovePod) to verify feasibility.
//
// Key validations:
// 1. For multi-GPU pods: ensure all victims are on the same node (same-node requirement)
// 2. Verify released GPU resources (TFLOPs, VRAM) are sufficient
// 3. Check GPU model/vendor/affinity constraints
// 4. Validate quota constraints
//
// This prevents "futile preemption" where Kubernetes selects victims but the high-priority
// pod still cannot schedule due to GPU-specific constraints.
func (s *GPUFit) validatePreemption(state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	nodeName := nodeInfo.Node().Name

	// Get allocation request from CycleState
	allocRequest, err := state.Read(CycleStateAllocateRequest)
	if err != nil {
		return fwk.NewStatus(fwk.Error, fmt.Sprintf("failed to read alloc request: %v", err))
	}
	allocReq := allocRequest.(*tfv1.AllocRequest)

	// Get scheduling result data
	filterResult, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		return fwk.NewStatus(fwk.Error, fmt.Sprintf("failed to read scheduling result: %v", err))
	}
	schedData := filterResult.(*GPUSchedulingStateData)

	// Get victims for this node
	podsToPreempt, ok := schedData.PreemptPods.Load(nodeName)
	if !ok {
		return fwk.NewStatus(fwk.Unschedulable, "no pods to preempt on this node")
	}
	victims, ok := podsToPreempt.(sets.Set[types.NamespacedName])
	if !ok {
		return fwk.NewStatus(fwk.Error, "invalid type for preempt pods")
	}

	victimList := victims.UnsortedList()
	//  Verify that preemption will release sufficient GPU resources
	// This calls CheckQuotaAndFilterSingleNodePreempt which:
	// - Simulates releasing victim GPU resources
	// - Applies GPU filters (resource, model, vendor, affinity, same-node)
	// - Checks quota constraints
	err = s.allocator.CheckQuotaAndFilterSingleNodePreempt(nodeName, allocReq, victims)
	if err != nil {
		s.logger.V(4).Info("GPU preemption validation failed",
			"pod", pod.Name,
			"namespace", pod.Namespace,
			"node", nodeName,
			"requiredGPUs", allocReq.Count,
			"victimsCount", victims.Len(),
			"victimList", victimList,
			"error", err.Error())
		return fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("preemption insufficient: %v", err))
	}

	// Preemption validated successfully
	s.logger.V(4).Info("GPU preemption validated successfully",
		"pod", pod.Name,
		"namespace", pod.Namespace,
		"node", nodeName,
		"requiredGPUs", allocReq.Count,
		"victimsCount", len(victimList),
		"victimPods", victimList)

	return fwk.NewStatus(fwk.Success, "")
}
