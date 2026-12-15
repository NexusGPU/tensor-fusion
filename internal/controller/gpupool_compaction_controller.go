package controller

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/metrics"
	"github.com/NexusGPU/tensor-fusion/internal/scheduler/expander"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/robfig/cron/v3"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/events"
	"k8s.io/client-go/util/retry"
	"k8s.io/kubernetes/pkg/scheduler"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// +kubebuilder:rbac:groups=core,resources=pods/eviction,verbs=create

// GPUPoolReconciler reconciles a GPUPool object
type GPUPoolCompactionReconciler struct {
	client.Client
	Scheme   *runtime.Scheme
	Recorder events.EventRecorder

	Allocator *gpuallocator.GpuAllocator

	// Scheduler is used by defrag to run FindNodesThatFitPod.
	// Nil means defrag is disabled.
	Scheduler *scheduler.Scheduler

	// KubeClient is used for the Eviction API. Nil means defrag is disabled.
	KubeClient kubernetes.Interface

	// Shared 5-field cron parser for defrag schedules.
	defragParser cron.Parser

	// key = pool name, value = *atomic.Bool.
	defragRunning sync.Map

	// defragStepFn is the strategy-2 entry point used by Reconcile.
	// Production leaves it nil so runDefragStep dispatches to the real
	// maybeRunDefragStep. Tests substitute it to exercise Reconcile's
	// gating without standing up a scheduler.
	defragStepFn func(ctx context.Context, pool *tfv1.GPUPool, normalRequeue time.Duration) time.Duration

	markDeletionNodes map[string]compactionNodeMarker

	// defragSimulate overrides simulateJointPlacement in unit tests so the
	// full-cohort preflight can be exercised without a live scheduler.
	defragSimulate func(ctx context.Context, pool *tfv1.GPUPool, cand *defragCandidate, maxWorkerPerNode int) (bool, *defragPlacementDiagnostics, error)

	// Expander lets defrag ask for a node on reserved capacity to replace a
	// node billed by the hour, see maybeRequestReservedReplacement. Nil means
	// nodes are never replaced, only existing reserved capacity is used.
	Expander *expander.NodeExpander

	// requestReservedReplacement overrides Expander.RequestReservedReplacement
	// in unit tests.
	requestReservedReplacement reservedReplacementFunc
}

type compactionNodeMarker struct {
	poolName string
	uid      types.UID
}

var defaultCompactionDuration = 1 * time.Minute
var newNodeProtectionDuration = 5 * time.Minute

const manualCompactionReconcileMaxDelay = 3 * time.Second

// to avoid concurrent job for node compaction, make sure the interval
var jobStarted sync.Map

// if it's AutoSelect mode, stop all Pods on it, and let ClusterAutoscaler or Karpenter to delete the node
// if it's Provision mode, stop all Pods on it, and destroy the Node from cloud provider

// Strategy #1: check if any empty node can be deleted (must satisfy 'allocatedCapacity + warmUpCapacity <= currentCapacity - toBeDeletedCapacity') -- Done

// Future: implement other compaction strategies (e.g. load-based, cost-based)
// Strategy #2: check if whole Pool can be bin-packing into less nodes, check from low-priority to high-priority nodes one by one, if workloads could be moved to other nodes (using a simulated scheduler), evict it and mark cordoned, let scheduler to re-schedule

// Strategy #3: check if any node can be reduced to 1/2 size. for remaining nodes, check if allocated size < 1/2 * total size, if so, check if can buy smaller instance, note that the compaction MUST be GPU level, not node level

// getGPUNodeClaimForCompaction returns the GPUNodeClaim name if the node can be compacted in provision mode.
// Returns empty string if the node should be skipped.
func (r *GPUPoolCompactionReconciler) getGPUNodeClaimForCompaction(ctx context.Context, gpuNode *tfv1.GPUNode) string {
	log := log.FromContext(ctx)
	gpuNodeClaimName := gpuNode.Labels[constants.ProvisionerLabelKey]
	if gpuNodeClaimName == "" {
		log.Info("skip existing nodes managed by other controller when compaction", "node", gpuNode.Name)
		return ""
	}
	gpuNodeClaimObj := &tfv1.GPUNodeClaim{}
	if err := r.Get(ctx, client.ObjectKey{Name: gpuNodeClaimName}, gpuNodeClaimObj); err != nil {
		if errors.IsNotFound(err) {
			log.Info("skip existing nodes managed by other controller when compaction", "node", gpuNode.Name)
			return ""
		}
		log.Error(err, "get gpuNodeClaim failed", "gpuNodeClaimName", gpuNodeClaimName)
		return ""
	}
	if !gpuNodeClaimObj.DeletionTimestamp.IsZero() {
		log.Info("[Warn] GPUNode deleting during compaction loop, this should not happen", "node", gpuNode.Name)
		return ""
	}
	return gpuNodeClaimName
}

type compactionPoolCapacity struct {
	availableTFlops int64
	availableVRAM   int64
	totalTFlops     int64
	totalVRAM       int64
	warmUpTFlops    int64
	warmUpVRAM      int64
	minTFlops       int64
	minVRAM         int64
}

func (r *GPUPoolCompactionReconciler) buildCompactionPoolCapacity(
	ctx context.Context,
	pool *tfv1.GPUPool,
	gpuStore map[types.NamespacedName]*tfv1.GPU,
) compactionPoolCapacity {
	log := log.FromContext(ctx)
	capacity := compactionPoolCapacity{}

	for _, gpu := range gpuStore {
		if !gpu.DeletionTimestamp.IsZero() || gpu.Labels[constants.GpuPoolKey] != pool.Name ||
			gpu.Status.UsedBy != tfv1.UsedByTensorFusion || len(gpu.Status.NodeSelector) == 0 {
			continue
		}

		k8sNodeName := gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
		if _, ok := r.markDeletionNodes[k8sNodeName]; ok {
			log.V(4).Info("skip node already marked for deletion when calculation capacity", "node", k8sNodeName)
			continue
		}

		capacity.availableTFlops += gpu.Status.Available.Tflops.Value()
		capacity.availableVRAM += gpu.Status.Available.Vram.Value()
		capacity.totalTFlops += gpu.Status.Capacity.Tflops.Value()
		capacity.totalVRAM += gpu.Status.Capacity.Vram.Value()
	}

	if pool.Spec.CapacityConfig != nil && pool.Spec.CapacityConfig.WarmResources != nil {
		capacity.warmUpTFlops = pool.Spec.CapacityConfig.WarmResources.TFlops.Value()
		capacity.warmUpVRAM = pool.Spec.CapacityConfig.WarmResources.VRAM.Value()
	}
	if pool.Spec.CapacityConfig != nil && pool.Spec.CapacityConfig.MinResources != nil {
		capacity.minTFlops = pool.Spec.CapacityConfig.MinResources.TFlops.Value()
		capacity.minVRAM = pool.Spec.CapacityConfig.MinResources.VRAM.Value()
	}

	log.Info("Found latest pool capacity constraints before compaction",
		"pool", pool.Name,
		"warmUpTFlops", capacity.warmUpTFlops,
		"warmUpVRAM", capacity.warmUpVRAM,
		"minTFlops", capacity.minTFlops,
		"minVRAM", capacity.minVRAM,
		"totalTFlops", capacity.totalTFlops,
		"totalVRAM", capacity.totalVRAM)

	return capacity
}

func (c *compactionPoolCapacity) canCompactNode(node *tfv1.GPUNode) bool {
	nodeCapTFlops := node.Status.TotalTFlops.Value()
	nodeCapVRAM := node.Status.TotalVRAM.Value()
	if nodeCapTFlops <= 0 || nodeCapVRAM <= 0 {
		return false
	}

	matchWarmUpCapacityConstraints := c.availableTFlops-nodeCapTFlops >= c.warmUpTFlops &&
		c.availableVRAM-nodeCapVRAM >= c.warmUpVRAM
	matchMinCapacityConstraint := c.totalTFlops-nodeCapTFlops >= c.minTFlops &&
		c.totalVRAM-nodeCapVRAM >= c.minVRAM
	return matchWarmUpCapacityConstraints && matchMinCapacityConstraint
}

func (c *compactionPoolCapacity) consumeNode(node *tfv1.GPUNode) {
	c.availableTFlops -= node.Status.TotalTFlops.Value()
	c.availableVRAM -= node.Status.TotalVRAM.Value()
	c.totalTFlops -= node.Status.TotalTFlops.Value()
	c.totalVRAM -= node.Status.TotalVRAM.Value()
}

func (r *GPUPoolCompactionReconciler) shouldSkipNodeForCompaction(
	gpuNode tfv1.GPUNode,
	nodeToWorker map[string]map[types.NamespacedName]struct{},
) bool {
	k8sNodeName := gpuNode.Name
	if _, marked := r.markDeletionNodes[k8sNodeName]; marked {
		return true
	}
	switch {
	case gpuNode.Labels[constants.SchedulingDoNotDisruptLabel] == constants.TrueStringValue:
		return true
	case len(nodeToWorker[k8sNodeName]) != 0:
		return true
	case gpuNode.Status.Phase != tfv1.TensorFusionGPUNodePhaseRunning:
		return true
	case gpuNode.CreationTimestamp.After(time.Now().Add(-newNodeProtectionDuration)):
		return true
	default:
		return false
	}
}

func (r *GPUPoolCompactionReconciler) recordProvisionCompaction(
	ctx context.Context,
	pool *tfv1.GPUPool,
	gpuNode *tfv1.GPUNode,
	capacity *compactionPoolCapacity,
	toDeleteGPUNodes *[]string,
) {
	k8sNodeName := gpuNode.Name
	gpuNodeClaimName := r.getGPUNodeClaimForCompaction(ctx, gpuNode)
	if gpuNodeClaimName == "" {
		return
	}

	capacity.consumeNode(gpuNode)
	r.markDeletionNodes[k8sNodeName] = compactionNodeMarker{poolName: pool.Name, uid: gpuNode.UID}
	metrics.SetAutoscalingMetrics(pool.Name, false)

	log.FromContext(ctx).Info("Empty node can be compacted - provision mode", "node", gpuNode.Name,
		"availableTFlopsAfterCompact", capacity.availableTFlops,
		"availableVRAMAfterCompact", capacity.availableVRAM,
		"warmUpTFlops", capacity.warmUpTFlops,
		"warmUpVRAM", capacity.warmUpVRAM,
		"nodeCapTFlops", gpuNode.Status.TotalTFlops.Value(),
		"nodeCapVRAM", gpuNode.Status.TotalVRAM.Value(),
	)

	*toDeleteGPUNodes = append(*toDeleteGPUNodes, gpuNodeClaimName)
	r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, "Compaction", "Compacting",
		"Node %s is empty and deletion won't impact warm-up capacity, try terminating it", gpuNode.Name)
}

func (r *GPUPoolCompactionReconciler) recordAutoSelectCompaction(
	ctx context.Context,
	poolName string,
	gpuNode *tfv1.GPUNode,
	capacity *compactionPoolCapacity,
) error {
	k8sNodeName := gpuNode.Name
	if err := r.Patch(ctx, &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: gpuNode.Name,
			Labels: map[string]string{
				constants.NodeDeletionMark: constants.TrueStringValue,
			},
		},
	}, client.Merge); err != nil {
		return err
	}

	capacity.consumeNode(gpuNode)
	r.markDeletionNodes[k8sNodeName] = compactionNodeMarker{poolName: poolName, uid: gpuNode.UID}
	metrics.SetAutoscalingMetrics(poolName, false)

	log.FromContext(ctx).Info("Empty node can be compacted - auto-select mode", "node", gpuNode.Name,
		"availableTFlopsAfterCompact", capacity.availableTFlops,
		"availableVRAMAfterCompact", capacity.availableVRAM,
		"warmUpTFlops", capacity.warmUpTFlops,
		"warmUpVRAM", capacity.warmUpVRAM,
		"nodeCapTFlops", gpuNode.Status.TotalTFlops.Value(),
		"nodeCapVRAM", gpuNode.Status.TotalVRAM.Value(),
	)
	return nil
}

func (r *GPUPoolCompactionReconciler) persistPendingDeletionNodes(
	ctx context.Context,
	pool *tfv1.GPUPool,
	toDeleteGPUNodes []string,
) error {
	if len(toDeleteGPUNodes) == 0 {
		return nil
	}

	pendingGPUNodeStateLock.Lock()
	PendingDeletionGPUNodes[pool.Name] = toDeleteGPUNodes
	pendingGPUNodeStateLock.Unlock()

	err := retry.RetryOnConflict(retry.DefaultBackoff, func() error {
		if err := r.Get(ctx, client.ObjectKey{Name: pool.Name}, pool); err != nil {
			if errors.IsNotFound(err) {
				return nil
			}
			return err
		}
		if pool.Annotations == nil {
			pool.Annotations = make(map[string]string)
		}
		pool.Annotations[constants.LastSyncTimeAnnotationKey] = time.Now().Format(time.RFC3339)
		return r.Patch(ctx, pool, client.Merge)
	})
	if err != nil {
		pendingGPUNodeStateLock.Lock()
		PendingDeletionGPUNodes[pool.Name] = []string{}
		pendingGPUNodeStateLock.Unlock()
		return err
	}

	log.FromContext(ctx).Info("GPU node compaction completed, pending deletion nodes: ",
		"name", pool.Name, "nodes", strings.Join(toDeleteGPUNodes, ","))
	return nil
}

// Strategy #4: check if any two same nodes can be merged into one larger node, and make the remained capacity bigger and node number less without violating the capacity constraint and saving the hidden management,license,monitoring costs, potentially schedule more workloads since remaining capacity is single cohesive piece rather than fragments
func (r *GPUPoolCompactionReconciler) checkNodeCompaction(ctx context.Context, pool *tfv1.GPUPool) error {
	log := log.FromContext(ctx)
	if r.markDeletionNodes == nil {
		r.markDeletionNodes = make(map[string]compactionNodeMarker)
	}

	// Strategy #1, terminate empty node
	allNodes := &tfv1.GPUNodeList{}
	if err := r.List(ctx, allNodes, client.MatchingLabels(map[string]string{
		fmt.Sprintf(constants.GPUNodePoolIdentifierLabelFormat, pool.Name): constants.TrueStringValue,
	})); err != nil {
		return fmt.Errorf("failed to list nodes : %w", err)
	}
	r.pruneMarkedDeletionNodes(ctx, pool, allNodes.Items)

	gpuStore, nodeToWorker, _ := r.Allocator.GetAllocationInfo()
	r.clearDeletionMarkOnBusyNodes(ctx, allNodes.Items, nodeToWorker)
	capacity := r.buildCompactionPoolCapacity(ctx, pool, gpuStore)

	toDeleteGPUNodes := []string{}
	for _, gpuNode := range compactionOrder(allNodes.Items) {
		if r.shouldSkipNodeForCompaction(*gpuNode, nodeToWorker) || !capacity.canCompactNode(gpuNode) {
			continue
		}
		if r.nodeAwaitsExpansionWorkload(ctx, gpuNode.Name) {
			log.V(4).Info("skip node the expander requested and still shields", "node", gpuNode.Name)
			continue
		}

		if pool.Spec.NodeManagerConfig.ProvisioningMode != tfv1.ProvisioningModeAutoSelect {
			r.recordProvisionCompaction(ctx, pool, gpuNode, &capacity, &toDeleteGPUNodes)
			continue
		}

		if err := r.recordAutoSelectCompaction(ctx, pool.Name, gpuNode, &capacity); err != nil {
			log.Error(err, "patch idle node failed", "node", gpuNode.Name)
		}
	}

	return r.persistPendingDeletionNodes(ctx, pool, toDeleteGPUNodes)
}

// compactionOrder returns the nodes in the order compaction should consider
// them. The warm-up and minimum capacity of the pool usually let only some of
// the empty nodes go, so the order decides which ones stay: nodes billed by the
// hour are given up first and nodes on reserved capacity, which cost the same
// whether they exist or not, are kept as the spare capacity. The capacity type
// is the karpenter.sh/capacity-type label the GPUNode mirrors from its Node;
// nodes of the same kind keep the order they were listed in.
func compactionOrder(gpuNodes []tfv1.GPUNode) []*tfv1.GPUNode {
	ordered := make([]*tfv1.GPUNode, 0, len(gpuNodes))
	for i := range gpuNodes {
		ordered = append(ordered, &gpuNodes[i])
	}
	sort.SliceStable(ordered, func(i, j int) bool {
		return utils.NodeReclaimRank(ordered[i].Labels) < utils.NodeReclaimRank(ordered[j].Labels)
	})
	return ordered
}

// clearDeletionMarkOnBusyNodes withdraws the auto-select should-delete mark
// from nodes that host TF workers again. The scheduler does not honor the
// mark, so a marked node can be reused; leaving the mark would keep defrag
// excluding a node that can no longer be reclaimed.
func (r *GPUPoolCompactionReconciler) clearDeletionMarkOnBusyNodes(
	ctx context.Context,
	gpuNodes []tfv1.GPUNode,
	nodeToWorker map[string]map[types.NamespacedName]struct{},
) {
	for i := range gpuNodes {
		nodeName := gpuNodes[i].Name
		if len(nodeToWorker[nodeName]) == 0 {
			continue
		}
		node := &corev1.Node{}
		if err := r.Get(ctx, client.ObjectKey{Name: nodeName}, node); err != nil {
			continue
		}
		if node.Labels[constants.NodeDeletionMark] != constants.TrueStringValue {
			continue
		}
		raw, err := metadataMergePatch(map[string]any{constants.NodeDeletionMark: nil}, nil)
		if err == nil {
			err = r.Patch(ctx, node, client.RawPatch(types.MergePatchType, raw))
		}
		if err != nil {
			log.FromContext(ctx).Error(err, "failed to clear deletion mark from busy node", "node", nodeName)
			continue
		}
		delete(r.markDeletionNodes, nodeName)
		log.FromContext(ctx).Info("cleared deletion mark from node hosting TF workers", "node", nodeName)
	}
}

// pruneMarkedDeletionNodes keeps the in-memory compaction guard aligned with
// the API objects. Without this sweep, a deleted node (or a recreated node
// with the same name) could leave a permanent marker that excluded it from
// every future capacity calculation.
func (r *GPUPoolCompactionReconciler) pruneMarkedDeletionNodes(
	ctx context.Context, pool *tfv1.GPUPool, gpuNodes []tfv1.GPUNode,
) {
	if len(r.markDeletionNodes) == 0 {
		return
	}
	activeNodes := make(map[string]*tfv1.GPUNode, len(gpuNodes))
	for i := range gpuNodes {
		activeNodes[gpuNodes[i].Name] = &gpuNodes[i]
	}

	pendingClaims := make(map[string]struct{})
	pendingGPUNodeStateLock.RLock()
	for _, claimName := range PendingDeletionGPUNodes[pool.Name] {
		pendingClaims[claimName] = struct{}{}
	}
	pendingGPUNodeStateLock.RUnlock()

	for nodeName, marker := range r.markDeletionNodes {
		if marker.poolName != pool.Name {
			continue
		}
		gpuNode, exists := activeNodes[nodeName]
		if !exists || (marker.uid != "" && gpuNode.UID != "" && marker.uid != gpuNode.UID) {
			delete(r.markDeletionNodes, nodeName)
			continue
		}
		if claimName := gpuNode.Labels[constants.ProvisionerLabelKey]; claimName != "" {
			if _, pending := pendingClaims[claimName]; pending {
				continue
			}
		}

		// Auto-select compaction marks the Kubernetes Node. If that mark is
		// gone, this is a new lifecycle for the same node name and the old
		// in-memory guard must not suppress it.
		node := &corev1.Node{}
		if err := r.Get(ctx, client.ObjectKey{Name: nodeName}, node); err != nil {
			if errors.IsNotFound(err) {
				delete(r.markDeletionNodes, nodeName)
			}
			continue
		}
		if node.Labels[constants.NodeDeletionMark] != constants.TrueStringValue {
			delete(r.markDeletionNodes, nodeName)
		}
	}
}

func (r *GPUPoolCompactionReconciler) getCompactionDuration(ctx context.Context, config *tfv1.NodeManagerConfig) time.Duration {
	log := log.FromContext(ctx)
	if config == nil || config.NodeCompaction == nil || config.NodeCompaction.Period == "" {
		log.V(4).Info("empty node compaction config, use default value", "duration", defaultCompactionDuration)
		return defaultCompactionDuration
	}
	duration, err := time.ParseDuration(config.NodeCompaction.Period)
	if err != nil {
		log.Error(err, "Can not parse NodeCompaction config, use default value", "input", config.NodeCompaction.Period)
		duration = defaultCompactionDuration
	}
	return duration
}

func (r *GPUPoolCompactionReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := log.FromContext(ctx)

	pool := &tfv1.GPUPool{}
	if err := r.Get(ctx, req.NamespacedName, pool); err != nil {
		if errors.IsNotFound(err) {
			r.cleanupPerPoolState(req)
			return ctrl.Result{}, nil
		}
		return ctrl.Result{}, err
	}

	if !pool.DeletionTimestamp.IsZero() {
		r.cleanupPerPoolState(req)
		log.Info("GPUPool is being deleted, skip compaction", "name", req.Name)
		return ctrl.Result{}, nil
	}

	needStartCompactionJob := true
	nextDuration := r.getCompactionDuration(ctx, pool.Spec.NodeManagerConfig)

	if lastCompactionTime, loaded := jobStarted.Load(req.String()); loaded {
		// last compaction is less than compaction interval, do nothing, unless its manual triggered
		if time.Now().Before(lastCompactionTime.(time.Time).Add(nextDuration)) {

			if manualCompactionValue, exists := pool.Annotations[constants.TensorFusionPoolManualCompaction]; exists {
				// Parse the annotation value as duration
				if manualTriggerTime, err := time.Parse(time.RFC3339, manualCompactionValue); err == nil {
					// not return empty result, will continue current reconcile logic
					if manualTriggerTime.After(time.Now().Add(-manualCompactionReconcileMaxDelay)) {
						log.Info("Manual compaction requested", "name", req.Name)
					} else {
						needStartCompactionJob = false
					}
				} else {
					log.Error(err, "Invalid manual compaction time", "name", req.Name, "time", manualCompactionValue)
					needStartCompactionJob = false
				}
			} else {
				// skip this reconcile, wait for the next ticker
				needStartCompactionJob = false
			}
		}
	}

	pendingGPUNodeStateLock.RLock()
	hasPendingClaim := len(PendingGPUNodeClaim[pool.Name]) > 0
	hasPendingDeletion := len(PendingDeletionGPUNodes[pool.Name]) > 0
	pendingGPUNodeStateLock.RUnlock()
	if !needStartCompactionJob || hasPendingClaim {
		// Even when the compaction interval gate is hit, defrag still
		// needs to make progress (drain a source node, sweep stale
		// markers). Skip only when new nodes are being added because
		// draining during capacity expansion is wasted churn.
		if !hasPendingClaim {
			if defragRequeue := r.dispatchDefragStep(ctx, pool, nextDuration); defragRequeue > 0 && defragRequeue < nextDuration {
				return ctrl.Result{RequeueAfter: defragRequeue}, nil
			}
		}
		log.Info("Skip compaction because node creating or duration not met", "name", req.Name)
		return ctrl.Result{RequeueAfter: nextDuration}, nil
	}
	if hasPendingDeletion {
		log.Info("Skip compaction because node deleting in progress", "name", req.Name)
		return ctrl.Result{RequeueAfter: nextDuration}, nil
	}

	jobStarted.Store(req.String(), time.Now())
	log.Info("Start compaction check for GPUPool", "name", req.Name)
	defer func() {
		log.Info("Finished compaction check for GPUPool", "name", req.Name)
	}()

	compactionErr := r.checkNodeCompaction(ctx, pool)
	if compactionErr != nil {
		return ctrl.Result{}, compactionErr
	}

	// Strategy #2: cron-driven defrag. Runs at most one source node per tick;
	// returns a shorter requeue when in flight so progress isn't pinned to
	// the compaction interval.
	if defragRequeue := r.dispatchDefragStep(ctx, pool, nextDuration); defragRequeue > 0 && defragRequeue < nextDuration {
		return ctrl.Result{RequeueAfter: defragRequeue}, nil
	}

	// Next ticker, timer set by user, won't impacted by other reconcile requests
	return ctrl.Result{RequeueAfter: nextDuration}, nil
}

// cleanupPerPoolState drops every per-pool entry across the compaction +
// defrag maps so a deleted GPUPool does not slowly accumulate in memory.
func (r *GPUPoolCompactionReconciler) cleanupPerPoolState(req ctrl.Request) {
	jobStarted.Delete(req.String())
	defragLastRunStats.Delete(req.Name)
	r.defragRunning.Delete(req.Name)
	for nodeName, marker := range r.markDeletionNodes {
		if marker.poolName == req.Name {
			delete(r.markDeletionNodes, nodeName)
		}
	}
}

// dispatchDefragStep dispatches to the test-injected defragStepFn when
// present, otherwise to the production maybeRunDefragStep.
func (r *GPUPoolCompactionReconciler) dispatchDefragStep(ctx context.Context, pool *tfv1.GPUPool, normalRequeue time.Duration) time.Duration {
	if r.defragStepFn != nil {
		return r.defragStepFn(ctx, pool, normalRequeue)
	}
	return r.maybeRunDefragStep(ctx, pool, normalRequeue)
}

// SetupWithManager sets up the controller with the Manager.
func (r *GPUPoolCompactionReconciler) SetupWithManager(mgr ctrl.Manager) error {
	r.markDeletionNodes = make(map[string]compactionNodeMarker)
	r.defragParser = cron.NewParser(cron.Minute | cron.Hour | cron.Dom | cron.Month | cron.Dow)
	return ctrl.NewControllerManagedBy(mgr).
		Named("gpupool-compaction").
		WatchesMetadata(&tfv1.GPUPool{}, &handler.EnqueueRequestForObject{}).
		Complete(r)
}

func SetTestModeCompactionPeriod() {
	defaultCompactionDuration = 700 * time.Millisecond
	newNodeProtectionDuration = 1000 * time.Millisecond
}
