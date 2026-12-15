// Strategy #2 for GPUPool compaction: move TF workers off low-utilization
// nodes so Strategy #1 can later reclaim the emptied nodes.
//
// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;patch
// +kubebuilder:rbac:groups=core,resources=pods/eviction,verbs=create
// +kubebuilder:rbac:groups=core,resources=nodes,verbs=get;list;patch;update
// +kubebuilder:rbac:groups=policy,resources=poddisruptionbudgets,verbs=get;list
package controller

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/config"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator/filter"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/go-logr/logr"
	corev1 "k8s.io/api/core/v1"
	policyv1 "k8s.io/api/policy/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	defaultDefragMaxDuration = 2 * time.Hour

	// Marker TTLs are deliberately decoupled from MaxDuration so a long
	// campaign window never traps a stuck eviction marker and a short
	// window never releases one while a drain is still in flight.
	//
	// EvictedPodMarker defaults to "infinite" so a stuck eviction marker
	// keeps blocking the next defrag round until the pod is actually
	// reconciled away. SourceNode defaults to 30m as a safety net for the
	// "stuck terminating workers" path; happy-path cleanup is driven by
	// hasActiveTensorFusionWorkerOnNode regardless of TTL.
	defaultDefragEvictedPodMarkerTTL = defragMarkerTTLInfinite
	defaultDefragSourceNodeMarkerTTL = 30 * time.Minute

	// defragMarkerTTLInfinite represents "no expiry"; isDefrag*MarkerStale
	// short-circuits to false when staleAfter <= 0, so the safety sweep
	// becomes a no-op for the corresponding marker class.
	defragMarkerTTLInfinite time.Duration = 0
	// defragMarkerTTLNeverKeyword is the user-facing literal that maps to
	// defragMarkerTTLInfinite (matched case-insensitively, surrounding
	// whitespace tolerated).
	defragMarkerTTLNeverKeyword = "never"

	defragStatusPersistTimeout = 30 * time.Second
	defragActiveStepRequeue    = 10 * time.Second
	// Keep reconciles frequent inside an active campaign window when there is
	// nothing to evict yet, so MaxDuration is not shadowed by a long compaction period.
	defragInWindowIdleRequeue = 60 * time.Second
)

const (
	defragEventStarted           = "DefragStarted"
	defragEventPodEvicted        = "DefragPodEvicted"
	defragEventPodEvictFailed    = "DefragPodEvictFailed"
	defragEventAbortNode         = "DefragAbortNode"
	defragEventSkipUnschedulable = "DefragSkipUnschedulable"
	defragEventSkipPDBBlocked    = "DefragSkipPDBBlocked"
	defragEventSkipMissingPDB    = "DefragSkipMissingPDB"
	defragEventBlockedSourceNode = "DefragBlockedBySourceNode"
	defragEventBlockedEvictedPod = "DefragBlockedByEvictedPod"
	defragEventEvictSkip         = "DefragNodeEvictSkip"
	defragEventFinished          = "DefragFinished"
	defragEventConfigInvalid     = "DefragConfigInvalid"
)

// schedulerFitPodAPI is satisfied by *scheduler.Scheduler only after the
// vendor patch (scripts/patch-scheduler.sh) exports the scheduler simulation
// API. The runtime assertion gives defrag a clear error for an unpatched or
// incompatible scheduler build.
type schedulerFitPodAPI interface {
	UpdateNodeInfoSnapshot(ctx context.Context) error
	// The Kubernetes 1.36 vendor patch exports the upstream scheduler method.
	FindNodesThatFitPod(
		ctx context.Context,
		schedFramework framework.Framework,
		state fwk.CycleState,
		podInfo *framework.QueuedPodInfo,
	) ([]fwk.NodeInfo, framework.Diagnosis, string, error)
}

// defragCompactScorer ties broken toward already-loaded GPUs to consolidate.
var defragCompactScorer = gpuallocator.NewStrategy(
	tfv1.PlacementModeCompactFirst,
	&config.GPUFitConfig{VramWeight: 0.5, TflopsWeight: 0.5},
	nil,
)

// Snapshot of the most recent defrag run for a pool.
type defragRunStats struct {
	StartTime        time.Time `json:"startTime"`
	EndTime          time.Time `json:"endTime"`
	CandidateNodes   int       `json:"candidateNodes"`
	ProcessedNodes   int       `json:"processedNodes"`
	EvictedPods      int       `json:"evictedPods"`
	EvictionFailures int       `json:"evictionFailures"`
	UnmovableNodes   int       `json:"unmovableNodes"`
	PDBBlockedNodes  int       `json:"pdbBlockedNodes"`
	MissingPDBNodes  int       `json:"missingPdbNodes"`
	FreshPodSkips    int       `json:"freshPodSkips"`
	DeadlineExceeded bool      `json:"deadlineExceeded"`
	// ReservedReplacements counts the nodes requested on reserved capacity to
	// take over the workers of a node billed by the hour.
	ReservedReplacements int `json:"reservedReplacements"`

	// replacementCandidate is the first node billed by the hour whose workers
	// found no room on the reserved capacity that exists, see
	// maybeRequestReservedReplacement.
	replacementCandidate *defragCandidate
}

// keyed by pool name -> *defragRunStats.
var defragLastRunStats sync.Map

func GetDefragLastRunStats() map[string]defragRunStats {
	out := map[string]defragRunStats{}
	defragLastRunStats.Range(func(k, v any) bool {
		name, _ := k.(string)
		stats, ok := v.(*defragRunStats)
		if !ok || stats == nil {
			return true
		}
		out[name] = *stats
		return true
	})
	return out
}

// ----- cron gating ------------------------------------------------------

// maybeRunDefragStep processes at most one source node per cron tick. Returns
// a non-zero requeue when the next wake-up should be sooner than the normal
// compaction interval.
func (r *GPUPoolCompactionReconciler) maybeRunDefragStep(ctx context.Context, pool *tfv1.GPUPool, normalRequeue time.Duration) time.Duration {
	logger := log.FromContext(ctx).WithValues("pool", pool.Name, "component", "defrag")

	// Sweep stale markers before any gate so an interrupted or disabled
	// defrag never leaves a source node marked (and unschedulable) forever.
	// This is also the escape hatch for a drain that cannot make progress.
	r.runDefragSafetySweep(ctx, pool)

	cfg := getDefragConfig(pool)
	if cfg == nil || !cfg.Enabled {
		return 0
	}
	if r.Scheduler == nil || r.KubeClient == nil {
		logger.V(4).Info("defrag skipped: scheduler or kube client not wired; set ENABLE_SCHEDULER=true and inject KubeClient")
		return 0
	}
	if r.Allocator == nil {
		return 0
	}
	if !r.Allocator.IsReady() {
		logger.V(4).Info("defrag skipped: allocator not ready")
		return 0
	}

	// A source node that is still draining keeps advancing regardless of
	// the cron window or the source-node guard below.
	if r.continueActiveDefragSourceNode(ctx, pool) {
		return defragActiveStepRequeue
	}

	schedule, err := utils.ParseTimezoneAwareCronSchedule(r.defragParser, cfg.Schedule, cfg.Timezone)
	if err != nil {
		logger.Error(err, "invalid defrag schedule config; defrag disabled",
			"schedule", cfg.Schedule, "timezone", cfg.Timezone)
		r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventConfigInvalid, defragEventConfigInvalid,
			"defrag disabled: %v", err)
		return 0
	}
	maxDuration := parseDefragMaxDuration(cfg.MaxDuration, logger)

	// Guards pause the pool when a same-pool evicted pod is still pending
	// reschedule or a source node is still draining. Letting multiple
	// source nodes accumulate would shrink capacity (scheduler excludes
	// source nodes as targets).
	guard := r.evaluateDefragGuards(ctx, pool)
	if guard.err != nil {
		logger.Error(guard.err, "evaluate defrag guards failed")
		return 0
	}
	if guard.blockedByEvictedPod {
		logger.V(4).Info("defrag paused: defrag-evicted pod still exists")
		r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, defragEventBlockedEvictedPod, defragEventBlockedEvictedPod,
			"defrag step paused: defrag-evicted pod still pending reschedule")
		return defragRequeueAfter(defragStepResult{blockedByEvictedPod: true}, normalRequeue)
	}
	if guard.blockedBySourceNode {
		logger.V(4).Info("defrag paused: defrag source node still active")
		r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, defragEventBlockedSourceNode, defragEventBlockedSourceNode,
			"defrag step paused: existing defrag source node is still draining")
		return defragRequeueAfter(defragStepResult{blockedBySourceNode: true}, normalRequeue)
	}

	now := time.Now()
	anchor := now.Add(-maxDuration).Add(-time.Minute)
	if pool.Status.LastDefragTime != nil {
		anchor = pool.Status.LastDefragTime.Time
	}
	campaign := selectDefragCampaign(schedule, anchor, now, maxDuration)
	if !campaign.due {
		logger.V(5).Info("defrag not due yet", "next", campaign.start, "anchor", anchor)
		return 0
	}
	if campaign.skipMissed {
		logger.Info("defrag campaign expired before this reconcile; skipping missed schedule window",
			"advancedAnchor", campaign.start, "maxDuration", maxDuration)
		r.advanceCampaignAnchor(ctx, pool, campaign.start, defragFinishReasonSkipMissed)
		return 0
	}

	flagAny, _ := r.defragRunning.LoadOrStore(pool.Name, &atomic.Bool{})
	flag, _ := flagAny.(*atomic.Bool)
	if !flag.CompareAndSwap(false, true) {
		logger.V(4).Info("defrag already running for this pool; skipping")
		return defragActiveStepRequeue
	}
	defer flag.Store(false)

	deadline := campaign.start.Add(maxDuration)
	runCtx, cancel := context.WithDeadline(ctx, deadline)
	defer cancel()
	result := r.runDefragStep(runCtx, pool.DeepCopy(), campaign.start)
	if reason, advance := decideDefragCampaignProgress(result, time.Now(), deadline); advance {
		r.advanceCampaignAnchor(ctx, pool, campaign.start, reason)
	}
	return defragRequeueAfter(result, normalRequeue)
}

func decideDefragCampaignProgress(result defragStepResult, now, deadline time.Time) (defragFinishReason, bool) {
	if result.finishReason == defragFinishReasonDeadline {
		return defragFinishReasonDeadline, true
	}
	if now.After(deadline) {
		return defragFinishReasonWindowClosed, true
	}
	return defragFinishReasonNone, false
}

func (r *GPUPoolCompactionReconciler) advanceCampaignAnchor(
	ctx context.Context,
	pool *tfv1.GPUPool,
	campaignStart time.Time,
	reason defragFinishReason,
) {
	logger := log.FromContext(ctx).WithValues("pool", pool.Name, "component", "defrag",
		"campaignStart", campaignStart, "reason", reason.String())
	persistCtx, persistCancel := context.WithTimeout(ctx, defragStatusPersistTimeout)
	defer persistCancel()
	if err := r.patchPoolLastDefragTime(persistCtx, pool, campaignStart); err != nil {
		logger.Error(err, "failed to patch pool.Status.LastDefragTime after defrag campaign end")
	}
	if err := r.clearAllDefragEvictSkipMarkersForPool(persistCtx, pool); err != nil {
		logger.Error(err, "failed to clear defrag evict-skip markers after defrag campaign end")
	}
}

type defragSchedule interface {
	Next(time.Time) time.Time
}

type defragCampaignDecision struct {
	start      time.Time
	due        bool
	skipMissed bool
}

func selectDefragCampaign(schedule defragSchedule, anchor, now time.Time, maxDuration time.Duration) defragCampaignDecision {
	campaignStart := schedule.Next(anchor)
	if campaignStart.After(now) {
		return defragCampaignDecision{start: campaignStart}
	}
	if now.Sub(campaignStart) <= maxDuration {
		return defragCampaignDecision{start: campaignStart, due: true}
	}

	latestActive, ok := latestScheduledDefragTick(schedule, now.Add(-maxDuration).Add(-time.Nanosecond), now)
	if ok {
		return defragCampaignDecision{start: latestActive, due: true}
	}
	return defragCampaignDecision{start: now, due: true, skipMissed: true}
}

func latestScheduledDefragTick(schedule defragSchedule, after, now time.Time) (time.Time, bool) {
	next := schedule.Next(after)
	if next.After(now) {
		return time.Time{}, false
	}
	latest := next
	for {
		candidate := schedule.Next(latest)
		if !candidate.After(latest) || candidate.After(now) {
			return latest, true
		}
		latest = candidate
	}
}

func getDefragConfig(pool *tfv1.GPUPool) *tfv1.NodeDefragConfig {
	if pool.Spec.NodeManagerConfig == nil ||
		pool.Spec.NodeManagerConfig.NodeCompaction == nil {
		return nil
	}
	return pool.Spec.NodeManagerConfig.NodeCompaction.Defrag
}

func parseDefragMaxDuration(raw string, logger interface{ Info(string, ...any) }) time.Duration {
	if raw == "" {
		return defaultDefragMaxDuration
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		logger.Info("invalid defrag maxDuration, falling back to default", "input", raw, "default", defaultDefragMaxDuration)
		return defaultDefragMaxDuration
	}
	return d
}

// parseDefragMarkerTTL accepts:
//   - "" or any unparseable / non-positive duration → defaultTTL fallback
//   - the case-insensitive literal "never" → defragMarkerTTLInfinite,
//     letting operators explicitly opt out of the safety sweep when they
//     want markers to live as long as the underlying object does
//   - any positive time.ParseDuration value → returned as-is
//
// The fieldName is logged on fallback so multi-field misconfigurations
// can be told apart in operator logs.
func parseDefragMarkerTTL(raw, fieldName string, defaultTTL time.Duration, logger interface{ Info(string, ...any) }) time.Duration {
	if raw == "" {
		return defaultTTL
	}
	if strings.EqualFold(strings.TrimSpace(raw), defragMarkerTTLNeverKeyword) {
		return defragMarkerTTLInfinite
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		logger.Info("invalid defrag marker TTL, falling back to default",
			"field", fieldName, "input", raw, "default", defaultTTL)
		return defaultTTL
	}
	return d
}

// defragMinPodAge is the minimum age a TF worker must reach before defrag may
// evict it. Reuses MaxDuration: a worker younger than the campaign window is
// treated as "still settling" to avoid re-evicting fresh reschedules.
func defragMinPodAge(cfg *tfv1.NodeDefragConfig, logger interface{ Info(string, ...any) }) time.Duration {
	if cfg == nil {
		return defaultDefragMaxDuration
	}
	return parseDefragMaxDuration(cfg.MaxDuration, logger)
}

func evictedPodMarkerTTL(cfg *tfv1.NodeDefragConfig, logger interface{ Info(string, ...any) }) time.Duration {
	if cfg == nil {
		return defaultDefragEvictedPodMarkerTTL
	}
	return parseDefragMarkerTTL(cfg.EvictedPodMarkerTTL, "evictedPodMarkerTTL", defaultDefragEvictedPodMarkerTTL, logger)
}

func sourceNodeMarkerTTL(cfg *tfv1.NodeDefragConfig, logger interface{ Info(string, ...any) }) time.Duration {
	if cfg == nil {
		return defaultDefragSourceNodeMarkerTTL
	}
	return parseDefragMarkerTTL(cfg.SourceNodeMarkerTTL, "sourceNodeMarkerTTL", defaultDefragSourceNodeMarkerTTL, logger)
}

// ----- main run ---------------------------------------------------------

type defragFinishReason int

const (
	defragFinishReasonNone defragFinishReason = iota
	defragFinishReasonDeadline
	defragFinishReasonNoCandidates
	defragFinishReasonAllSkipped
	defragFinishReasonSkipMissed
	defragFinishReasonWindowClosed
)

func (r defragFinishReason) String() string {
	switch r {
	case defragFinishReasonDeadline:
		return "deadline"
	case defragFinishReasonNoCandidates:
		return "noCandidates"
	case defragFinishReasonAllSkipped:
		return "allSkipped"
	case defragFinishReasonSkipMissed:
		return "skipMissed"
	case defragFinishReasonWindowClosed:
		return "windowClosed"
	default:
		return "none"
	}
}

type defragStepResult struct {
	evictedNode         bool
	abortedNode         bool
	finishCampaign      bool
	finishReason        defragFinishReason
	blockedByEvictedPod bool
	blockedBySourceNode bool
	idleStep            bool
}

func defragRequeueAfter(result defragStepResult, normalRequeue time.Duration) time.Duration {
	if normalRequeue <= 0 {
		normalRequeue = defaultCompactionDuration
	}
	if result.evictedNode || result.abortedNode || result.blockedByEvictedPod || result.blockedBySourceNode {
		if defragActiveStepRequeue < normalRequeue {
			return defragActiveStepRequeue
		}
	}
	if result.idleStep && result.finishReason != defragFinishReasonDeadline {
		if defragInWindowIdleRequeue < normalRequeue {
			return defragInWindowIdleRequeue
		}
	}
	return normalRequeue
}

// runDefragStep evicts at most one source node within the campaign deadline.
// Caller must have already run the safety sweep and confirmed guards are
// clear; this function does not repeat them.
func (r *GPUPoolCompactionReconciler) runDefragStep(
	ctx context.Context,
	pool *tfv1.GPUPool,
	runStart time.Time,
) defragStepResult {
	l := log.FromContext(ctx).WithValues("pool", pool.Name, "component", "defrag", "runStart", runStart)

	stats := &defragRunStats{StartTime: runStart}
	startedAnnounced := false
	announceStart := func() {
		if startedAnnounced {
			return
		}
		startedAnnounced = true
		r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, defragEventStarted, defragEventStarted,
			"defrag step started at %s", runStart.Format(time.RFC3339))
	}
	defer func() {
		stats.EndTime = time.Now()
		defragLastRunStats.Store(pool.Name, stats)
		if !startedAnnounced {
			return
		}
		r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, defragEventFinished, defragEventFinished,
			"defrag step finished: candidates=%d processed=%d evicted=%d failed=%d unmovable=%d pdbBlocked=%d missingPdb=%d freshSkip=%d deadline=%t",
			stats.CandidateNodes, stats.ProcessedNodes, stats.EvictedPods, stats.EvictionFailures,
			stats.UnmovableNodes, stats.PDBBlockedNodes, stats.MissingPDBNodes, stats.FreshPodSkips, stats.DeadlineExceeded)
	}()

	candidates, err := r.collectDefragCandidates(ctx, pool, stats)
	if err != nil {
		l.Error(err, "collect defrag candidates failed")
		return defragStepResult{}
	}
	stats.CandidateNodes = len(candidates)
	if len(candidates) == 0 {
		l.V(4).Info("no defrag candidates")
		return defragStepResult{
			finishCampaign: true,
			finishReason:   defragFinishReasonNoCandidates,
			idleStep:       true,
		}
	}

	announceStart()

	maxWorkerPerNode := r.Allocator.MaxWorkerPerNode()
	result := runDefragCandidateLoop(ctx, candidates, stats, func(cand *defragCandidate) defragCandidateOutcome {
		return r.processDefragCandidate(ctx, pool, cand, maxWorkerPerNode, stats)
	})
	if result.finishReason == defragFinishReasonDeadline {
		l.Info("defrag deadline exceeded", "remaining", len(candidates)-stats.ProcessedNodes)
	}
	if result.finishReason == defragFinishReasonAllSkipped && stats.replacementCandidate != nil {
		// Nothing could be moved in this step, and at least one node billed by
		// the hour is stuck only because no node on reserved capacity has room.
		r.maybeRequestReservedReplacement(ctx, pool, stats.replacementCandidate, stats)
	}
	return result
}

func ctxDone(ctx context.Context) bool {
	select {
	case <-ctx.Done():
		return true
	default:
		return false
	}
}

func runDefragCandidateLoop(
	ctx context.Context,
	candidates []*defragCandidate,
	stats *defragRunStats,
	process func(*defragCandidate) defragCandidateOutcome,
) defragStepResult {
	for _, cand := range candidates {
		if ctxDone(ctx) {
			stats.DeadlineExceeded = true
			return defragStepResult{
				finishCampaign: true,
				finishReason:   defragFinishReasonDeadline,
			}
		}
		stats.ProcessedNodes++
		switch process(cand) {
		case defragCandidateSkipped:
			continue
		case defragCandidateEvicted:
			return defragStepResult{evictedNode: true}
		case defragCandidateAborted:
			return defragStepResult{abortedNode: true}
		case defragCandidateDeadline:
			return defragStepResult{
				finishCampaign: true,
				finishReason:   defragFinishReasonDeadline,
			}
		}
	}
	return defragStepResult{
		finishCampaign: true,
		finishReason:   defragFinishReasonAllSkipped,
		idleStep:       true,
	}
}

// ----- candidate filtering + sorting ------------------------------------

type defragCandidate struct {
	nodeName         string
	gpuNodeName      string
	totalPoolGPUs    int
	usedPoolGPUs     int
	utilizationScore float64 // 0..100 for stable sort
	workerPods       []*corev1.Pod
	// reservedCapacity: the node runs on reserved capacity
	// (karpenter.sh/capacity-type=reserved). Only set while the scheduler
	// prefers reserved capacity, see defragCapacityTypeAware.
	reservedCapacity bool
	// hourlyBilled: the node is on-demand or spot, by its
	// karpenter.sh/capacity-type label. Only set while the scheduler prefers
	// reserved capacity. Such a node is worth emptying onto reserved capacity
	// whatever its load, and worth replacing by a node on reserved capacity.
	hourlyBilled bool
	// aboveThreshold: the node is used more than utilizationThresholdPercent
	// allows for a defrag source. It is a candidate all the same because it
	// is hourlyBilled, and its workers may only move onto reserved capacity,
	// see defragTargetDirectionGate.
	aboveThreshold bool
	// poolHasReservedNode: the pool has a running node on reserved capacity
	// other than this one. Without one an aboveThreshold candidate has no
	// possible target and is not simulated.
	poolHasReservedNode bool
}

func (r *GPUPoolCompactionReconciler) collectDefragCandidates(ctx context.Context, pool *tfv1.GPUPool, stats *defragRunStats) ([]*defragCandidate, error) {
	cfg := getDefragConfig(pool)
	if cfg == nil {
		return nil, nil
	}
	minPodAge := defragMinPodAge(cfg, log.FromContext(ctx))
	now := time.Now()

	allNodes := &tfv1.GPUNodeList{}
	if err := r.List(ctx, allNodes, client.MatchingLabels(map[string]string{
		fmt.Sprintf(constants.GPUNodePoolIdentifierLabelFormat, pool.Name): constants.TrueStringValue,
	})); err != nil {
		return nil, fmt.Errorf("list gpu nodes: %w", err)
	}

	nodeGpuStore := r.Allocator.GetNodeGpuStore()
	nodeWorkerStore := r.Allocator.GetNodeWorkerStoreSnapshot()

	threshold := float64(cfg.UtilizationThresholdPercent)
	capacityTypeAware := r.defragCapacityTypeAware()
	out := make([]*defragCandidate, 0, len(allNodes.Items))
	reservedNodes := 0
	if capacityTypeAware {
		reservedNodes = countRunningReservedNodes(allNodes.Items)
	}

	for i := range allNodes.Items {
		gpuNode := &allNodes.Items[i]
		if gpuNode.Labels[constants.SchedulingDoNotDisruptLabel] == constants.TrueStringValue {
			continue
		}
		if !gpuNode.DeletionTimestamp.IsZero() {
			continue
		}
		if gpuNode.Status.Phase != tfv1.TensorFusionGPUNodePhaseRunning {
			continue
		}

		k8sNodeName := gpuNode.Name
		k8sNode := &corev1.Node{}
		if err := r.Get(ctx, client.ObjectKey{Name: k8sNodeName}, k8sNode); err != nil {
			if !apierrors.IsNotFound(err) {
				log.FromContext(ctx).V(4).Info("skip defrag candidate: get node failed",
					"node", k8sNodeName, "pool", pool.Name, "err", err.Error())
			}
			continue
		}
		if k8sNode.Spec.Unschedulable {
			continue
		}
		// Scheduler intentionally does not honor evict-skip, so an
		// already-evicted pod may land back on the same node. That's
		// acceptable: defrag just stops re-evicting it this campaign.
		if k8sNode.Labels[constants.DefragEvictSkipNodeLabel] == constants.TrueStringValue &&
			defragEvictSkipNodeBelongsToPool(pool.Name, k8sNode) {
			log.FromContext(ctx).V(4).Info("skip defrag candidate: node on defrag evict-skip list",
				"node", k8sNodeName, "pool", pool.Name)
			continue
		}

		nodeGPUs := nodeGpuStore[k8sNodeName]
		if len(nodeGPUs) == 0 {
			continue
		}
		total, used := countPoolGPUUsage(nodeGPUs, pool.Name)
		if total == 0 {
			continue
		}
		if used == 0 {
			continue
		}
		utilization := gpuUtilizationPercent(used, total)
		reservedCapacity := capacityTypeAware && utils.IsReservedCapacityNode(k8sNode.Labels)
		hourlyBilled := capacityTypeAware && utils.IsHourlyBilledNode(k8sNode.Labels)
		aboveThreshold := utilization > threshold
		if aboveThreshold && !hourlyBilled {
			continue
		}
		// A node billed by the hour stays a candidate above the threshold. The
		// threshold keeps defrag from shuffling the workers of a well-used
		// node around for little gain; here the gain is the whole node, as
		// its workers can run on reserved capacity that is paid for anyway.
		// A node without a capacity type label is not known to be billed by
		// the hour, so clusters that do not use the label see no change.

		// Native (non-TF) GPU pods will keep this node occupied even after we
		// drain all TF workers, so Strategy #1 cannot reclaim it. Skip it
		// before doing the heavier worker / PDB scans.
		if hasNative, nativePod, nativeErr := r.nodeHasNativeGPUPod(ctx, k8sNodeName); nativeErr != nil {
			log.FromContext(ctx).V(4).Info("skip defrag candidate: list pods on node failed",
				"node", k8sNodeName, "pool", pool.Name, "err", nativeErr.Error())
			continue
		} else if hasNative {
			log.FromContext(ctx).V(4).Info("skip defrag candidate: node hosts native GPU pod",
				"node", k8sNodeName,
				"pod", nativePod.Namespace+"/"+nativePod.Name)
			continue
		}

		pods, err := r.listNodeWorkerPods(ctx, k8sNodeName, nodeWorkerStore[k8sNodeName])
		if err != nil {
			log.FromContext(ctx).V(4).Info("skip defrag candidate: list worker pods failed",
				"node", k8sNodeName, "pool", pool.Name, "err", err.Error())
			continue
		}
		if len(pods) == 0 {
			continue
		}
		if freshPod, ok := findFreshDefragWorker(now, minPodAge, pods); ok {
			log.FromContext(ctx).V(4).Info("skip defrag candidate: contains fresh TF worker",
				"node", k8sNodeName,
				"pod", freshPod.Namespace+"/"+freshPod.Name,
				"createdAt", freshPod.CreationTimestamp.Time,
				"minAge", minPodAge)
			continue
		}

		// Defrag refuses to evict workers without a real PDB guardrail.
		missingPod, pdbErr := r.findWorkerMissingPDB(ctx, pods)
		if pdbErr != nil {
			log.FromContext(ctx).Error(pdbErr, "skip defrag candidate: list PDB failed",
				"node", k8sNodeName, "pool", pool.Name)
			continue
		}
		if missingPod != nil {
			// Before nodes billed by the hour stayed candidates above the
			// threshold, such a node was skipped without a word. Keep it that
			// way in pools that have no reserved capacity to move to, which
			// is most of them.
			r.reportDefragMissingPDB(ctx, pool, k8sNodeName, missingPod, stats, aboveThreshold && reservedNodes == 0)
			continue
		}

		out = append(out, &defragCandidate{
			nodeName:         k8sNodeName,
			gpuNodeName:      gpuNode.Name,
			totalPoolGPUs:    total,
			usedPoolGPUs:     used,
			utilizationScore: utilization,
			workerPods:       pods,
			reservedCapacity: reservedCapacity,
			hourlyBilled:     hourlyBilled,
			aboveThreshold:   aboveThreshold,
		})
	}
	for _, cand := range out {
		// Candidates above the threshold are never on reserved capacity
		// themselves, so every reserved node counted is another node.
		cand.poolHasReservedNode = reservedNodes > 0
	}

	sortDefragCandidates(out)
	return out, nil
}

func countRunningReservedNodes(gpuNodes []tfv1.GPUNode) int {
	count := 0
	for i := range gpuNodes {
		gpuNode := &gpuNodes[i]
		if gpuNode.DeletionTimestamp.IsZero() && gpuNode.Status.Phase == tfv1.TensorFusionGPUNodePhaseRunning &&
			utils.IsReservedCapacityNode(gpuNode.Labels) {
			count++
		}
	}
	return count
}

// reportDefragMissingPDB records that a node is no defrag candidate because
// one of its workers has no PodDisruptionBudget, as a warning event on the
// pool, or only in the log when quiet is set.
func (r *GPUPoolCompactionReconciler) reportDefragMissingPDB(
	ctx context.Context, pool *tfv1.GPUPool, nodeName string, missingPod *corev1.Pod, stats *defragRunStats, quiet bool,
) {
	if quiet {
		log.FromContext(ctx).V(4).Info("skip defrag candidate above the threshold: worker without PodDisruptionBudget",
			"node", nodeName, "pod", missingPod.Namespace+"/"+missingPod.Name)
		return
	}
	if stats != nil {
		stats.MissingPDBNodes++
	}
	r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventSkipMissingPDB, defragEventSkipMissingPDB,
		"node %s skipped from defrag: pod %s/%s has no PodDisruptionBudget covering it; please add a PDB to enable safe defrag",
		nodeName, missingPod.Namespace, missingPod.Name)
}

// sortDefragCandidates orders the source nodes of a defrag step. Nodes billed
// by the hour come before nodes on reserved capacity: emptying one of them
// stops a bill, emptying a reserved node only tidies up. Within each kind the
// emptiest node is drained first.
func sortDefragCandidates(candidates []*defragCandidate) {
	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].reservedCapacity != candidates[j].reservedCapacity {
			return !candidates[i].reservedCapacity
		}
		return candidates[i].utilizationScore < candidates[j].utilizationScore
	})
}

// defragCapacityTypeAware reports whether defrag tells reserved capacity from
// other nodes. It follows the scheduler's preferReservedCapacity setting,
// because defrag only evicts: the scheduler places the replacement Pod, and a
// move planned against its ranking would send the Pod straight back.
func (r *GPUPoolCompactionReconciler) defragCapacityTypeAware() bool {
	return r.Allocator != nil && r.Allocator.PreferReservedCapacity()
}

// sweepStaleDefragEvictedPodMarkers is best-effort: a stale pod must not block
// cleanup of the rest, so per-pod failures only log.
func (r *GPUPoolCompactionReconciler) sweepStaleDefragEvictedPodMarkers(ctx context.Context, pool *tfv1.GPUPool) error {
	if pool == nil {
		return errors.New("pool is nil")
	}
	podList := &corev1.PodList{}
	if err := r.List(ctx, podList, client.MatchingLabels{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}); err != nil {
		return fmt.Errorf("list defrag-evicted pods: %w", err)
	}
	staleAfter := evictedPodMarkerTTL(getDefragConfig(pool), log.FromContext(ctx))
	now := time.Now()
	for i := range podList.Items {
		pod := &podList.Items[i]
		if !defragEvictedPodBelongsToPool(pool.Name, pod) {
			continue
		}
		if !isDefragEvictedPodMarkerStale(pod, now, staleAfter) {
			continue
		}
		if err := r.clearPodDefragEvictedMarker(ctx, pod); err != nil {
			log.FromContext(ctx).Error(err, "clear stale defrag-evicted pod marker",
				"pod", pod.Namespace+"/"+pod.Name, "pool", pool.Name)
		}
	}
	return nil
}

// hasActiveDefragEvictedPods is a pure read; the caller must have already
// run sweepStaleDefragEvictedPodMarkers so a stale leftover does not block
// the pool forever.
func (r *GPUPoolCompactionReconciler) hasActiveDefragEvictedPods(ctx context.Context, pool *tfv1.GPUPool) (bool, error) {
	if pool == nil {
		return false, errors.New("pool is nil")
	}
	podList := &corev1.PodList{}
	if err := r.List(ctx, podList, client.MatchingLabels{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}); err != nil {
		return false, fmt.Errorf("list defrag-evicted pods: %w", err)
	}
	staleAfter := evictedPodMarkerTTL(getDefragConfig(pool), log.FromContext(ctx))
	now := time.Now()
	for i := range podList.Items {
		pod := &podList.Items[i]
		if !defragEvictedPodBelongsToPool(pool.Name, pod) {
			continue
		}
		if isDefragEvictedPodMarkerStale(pod, now, staleAfter) {
			continue
		}
		return true, nil
	}
	return false, nil
}

// runDefragSafetySweep runs the three independent stale-marker cleanups.
// Each sub-sweep is best-effort: a failure must not block the others.
func (r *GPUPoolCompactionReconciler) runDefragSafetySweep(ctx context.Context, pool *tfv1.GPUPool) {
	if pool == nil {
		return
	}
	logger := log.FromContext(ctx)
	if err := r.sweepStaleDefragEvictedPodMarkers(ctx, pool); err != nil {
		logger.Error(err, "safety sweep: stale defrag-evicted pod markers", "pool", pool.Name)
	}
	if err := r.cleanupStaleDefragSourceMarkers(ctx, pool); err != nil {
		logger.Error(err, "safety sweep: stale defrag source-node markers", "pool", pool.Name)
	}
	if err := r.cleanupStaleDefragEvictSkipMarkers(ctx, pool); err != nil {
		logger.Error(err, "safety sweep: stale defrag evict-skip markers", "pool", pool.Name)
	}
}

type defragGuardDecision struct {
	blockedByEvictedPod bool
	blockedBySourceNode bool
	err                 error
}

// evaluateDefragGuards is read-only; the sweep must run first so a
// stale-but-not-yet-cleaned marker does not falsely block the pool.
func (r *GPUPoolCompactionReconciler) evaluateDefragGuards(ctx context.Context, pool *tfv1.GPUPool) defragGuardDecision {
	if pool == nil {
		return defragGuardDecision{err: errors.New("pool is nil")}
	}
	blockedByPod, err := r.hasActiveDefragEvictedPods(ctx, pool)
	if err != nil {
		return defragGuardDecision{err: fmt.Errorf("check defrag-evicted pods: %w", err)}
	}
	if blockedByPod {
		return defragGuardDecision{blockedByEvictedPod: true}
	}
	blockedByNode, err := r.hasActiveDefragSourceNodes(ctx, pool)
	if err != nil {
		return defragGuardDecision{err: fmt.Errorf("check active defrag source nodes: %w", err)}
	}
	if blockedByNode {
		return defragGuardDecision{blockedBySourceNode: true}
	}
	return defragGuardDecision{}
}

// hasActiveDefragSourceNodes reports whether any node still carries the defrag
// hasActiveDefragSourceNodes pauses new evictions while any same-pool source
// node is still draining. Sweep must run first or stale markers will falsely
// block the pool.
func (r *GPUPoolCompactionReconciler) hasActiveDefragSourceNodes(ctx context.Context, pool *tfv1.GPUPool) (bool, error) {
	if pool == nil {
		return false, errors.New("pool is nil")
	}
	nodeList := &corev1.NodeList{}
	if err := r.List(ctx, nodeList, client.MatchingLabels{
		constants.DefragSourceNodeLabel: constants.TrueStringValue,
	}); err != nil {
		return false, fmt.Errorf("list defrag source nodes: %w", err)
	}
	for i := range nodeList.Items {
		node := &nodeList.Items[i]
		if defragSourceNodeBelongsToPool(pool.Name, node) {
			return true, nil
		}
	}
	return false, nil
}

func defragEvictedPodBelongsToPool(poolName string, pod *corev1.Pod) bool {
	if pod == nil || poolName == "" {
		return false
	}
	if evictedPodMarker.belongsToPool(pod, poolName) {
		return true
	}
	// Legacy fallback for markers written before
	// DefragEvictedPodPoolAnnotation existed.
	return pod.Annotations[constants.GpuPoolKey] == poolName
}

func isDefragEvictedPodMarkerStale(pod *corev1.Pod, now time.Time, staleAfter time.Duration) bool {
	if pod == nil || staleAfter <= 0 || pod.Annotations == nil {
		return false
	}
	raw := pod.Annotations[constants.DefragEvictedPodSinceAnnotation]
	if raw == "" {
		return false
	}
	since, err := time.Parse(time.RFC3339, raw)
	if err != nil {
		return false
	}
	return now.Sub(since) > staleAfter
}

func (r *GPUPoolCompactionReconciler) cleanupStaleDefragSourceMarkers(ctx context.Context, pool *tfv1.GPUPool) error {
	if pool == nil {
		return errors.New("pool is nil")
	}
	logger := log.FromContext(ctx)
	staleAfter := sourceNodeMarkerTTL(getDefragConfig(pool), logger)
	now := time.Now()

	nodeList := &corev1.NodeList{}
	if err := r.List(ctx, nodeList, client.MatchingLabels{
		constants.DefragSourceNodeLabel: constants.TrueStringValue,
	}); err != nil {
		return fmt.Errorf("list defrag source nodes: %w", err)
	}

	// Best-effort: a per-node failure must not block cleanup of the rest,
	// otherwise one stuck node freezes source-marker cleanup pool-wide.
	for i := range nodeList.Items {
		node := &nodeList.Items[i]
		if !defragSourceNodeBelongsToPool(pool.Name, node) {
			continue
		}
		// Use the API (including Terminating pods): a node whose workers
		// are all Terminating is not empty yet, and clearing the marker
		// early would let replacements flow back before the pods are gone.
		workers, err := r.listAllTensorFusionWorkersOnNode(ctx, node.Name)
		if err != nil {
			logger.Error(err, "skip source-marker cleanup: list TF workers failed",
				"node", node.Name, "pool", pool.Name)
			continue
		}
		if !isDefragSourceNodeMarkerStale(node, now, staleAfter, len(workers) > 0) {
			continue
		}
		if err := r.clearNodeDefragSourceMarker(ctx, node.Name); err != nil {
			logger.Error(err, "clear stale defrag source marker failed",
				"node", node.Name, "pool", pool.Name)
			continue
		}
	}
	return nil
}

func (r *GPUPoolCompactionReconciler) hasActiveTensorFusionWorkerOnNode(ctx context.Context, nodeName string) (bool, error) {
	pods, err := r.currentNodeWorkerPods(ctx, nodeName)
	if err != nil {
		return false, err
	}
	return len(pods) > 0, nil
}

func defragSourceNodeBelongsToPool(poolName string, node *corev1.Node) bool {
	return sourceNodeMarker.belongsToPool(node, poolName)
}

// isDefragSourceNodeMarkerStale releases the source-node marker either when
// the node has no active TF worker (happy path) or when the marker has
// outlived staleAfter (safety net for stuck terminating workers). Callers
// must ensure no same-pool defrag-evicted pod is still in flight, otherwise
// the source node may be selected as a target while its original workers
// are still being rescheduled.
func isDefragSourceNodeMarkerStale(node *corev1.Node, now time.Time, staleAfter time.Duration, hasActiveWorkers bool) bool {
	if node == nil || node.Annotations == nil {
		return false
	}
	raw := node.Annotations[constants.DefragSourceNodeSinceAnnotation]
	if raw == "" {
		return false
	}
	if !hasActiveWorkers {
		return true
	}
	if staleAfter <= 0 {
		return false
	}
	since, err := time.Parse(time.RFC3339, raw)
	if err != nil {
		return false
	}
	return now.Sub(since) > staleAfter
}

func countPoolGPUUsage(gpus map[string]*tfv1.GPU, poolName string) (total, used int) {
	for _, g := range gpus {
		if g == nil {
			continue
		}
		if g.Labels[constants.GpuPoolKey] != poolName {
			continue
		}
		if g.Status.UsedBy != "" && g.Status.UsedBy != tfv1.UsedByTensorFusion {
			continue
		}
		if g.Status.Capacity == nil || g.Status.Available == nil {
			continue
		}
		total++
		if !isGPUFullyAvailable(g) {
			used++
		}
	}
	return
}

// isGPUFullyAvailable is the inverse of the "used" predicate inside
// countPoolGPUUsage so source and budget sides share one definition.
func isGPUFullyAvailable(g *tfv1.GPU) bool {
	if g == nil || g.Status.Available == nil || g.Status.Capacity == nil {
		return false
	}
	return g.Status.Available.Tflops.Cmp(g.Status.Capacity.Tflops) >= 0 &&
		g.Status.Available.Vram.Cmp(g.Status.Capacity.Vram) >= 0
}

// gpuUtilizationPercent is shared by the candidate source-side view and the
// simulation budget side; keeping both on one helper is what makes the
// monotonicity gate sound.
func gpuUtilizationPercent(used, total int) float64 {
	if total == 0 {
		return 0
	}
	return float64(used) * 100 / float64(total)
}

func budgetUtilizationPercent(nb *nodeBudget) float64 {
	if nb == nil {
		return 0
	}
	return gpuUtilizationPercent(nb.usedGPUs, nb.totalGPUs)
}

func (r *GPUPoolCompactionReconciler) listNodeWorkerPods(
	ctx context.Context,
	nodeName string,
	workerSet map[types.NamespacedName]struct{},
) ([]*corev1.Pod, error) {
	pods := make([]*corev1.Pod, 0, len(workerSet))
	for nn := range workerSet {
		pod := &corev1.Pod{}
		if err := r.Get(ctx, nn, pod); err != nil {
			if apierrors.IsNotFound(err) {
				continue
			}
			return nil, fmt.Errorf("get pod %s: %w", nn.String(), err)
		}
		if pod.Spec.NodeName != nodeName {
			continue
		}
		if !pod.DeletionTimestamp.IsZero() {
			continue
		}
		if !utils.IsTensorFusionWorker(pod) {
			continue
		}
		pods = append(pods, pod)
	}
	// The worker store is a map, so iteration order is random. Sort once
	// here so planning and eviction order are deterministic across
	// reconciles and restarts.
	sortDefragWorkerPods(pods)
	return pods, nil
}

// sortDefragWorkerPods orders pods deterministically (namespace, name, UID).
// The worker store is a map and the API list order is not stable, so without
// this the greedy placement preflight could flap feasible/infeasible across
// reconciles.
func sortDefragWorkerPods(pods []*corev1.Pod) {
	sort.SliceStable(pods, func(i, j int) bool {
		if pods[i].Namespace != pods[j].Namespace {
			return pods[i].Namespace < pods[j].Namespace
		}
		if pods[i].Name != pods[j].Name {
			return pods[i].Name < pods[j].Name
		}
		return pods[i].UID < pods[j].UID
	})
}

// ----- per-candidate processing ----------------------------------------

type defragCandidateOutcome int

const (
	defragCandidateSkipped defragCandidateOutcome = iota
	defragCandidateEvicted
	defragCandidateAborted
	defragCandidateDeadline
)

func (r *GPUPoolCompactionReconciler) processDefragCandidate(
	ctx context.Context,
	pool *tfv1.GPUPool,
	cand *defragCandidate,
	maxWorkerPerNode int,
	stats *defragRunStats,
) defragCandidateOutcome {
	l := log.FromContext(ctx).WithValues("pool", pool.Name, "node", cand.nodeName,
		"utilization", cand.utilizationScore, "workerCount", len(cand.workerPods))

	refreshedPods, err := r.currentNodeWorkerPods(ctx, cand.nodeName)
	if err != nil {
		l.Error(err, "refresh worker pods failed; skip candidate")
		return defragCandidateSkipped
	}
	if len(refreshedPods) == 0 {
		return defragCandidateSkipped
	}
	cand.workerPods = refreshedPods
	return r.evictSingleDefragPod(ctx, pool, cand, maxWorkerPerNode, stats, l)
}

// evictSingleDefragPod runs the complete-cohort placement preflight and then
// evicts exactly one pod. The candidate keeps every remaining worker for the
// preflight (so pod A is never evicted unless pod B also has a landing); only
// the selected pod is handed to evictWorkerPods. The next pod is planned by a
// later reconcile, after the cluster shows no eviction in flight. No target
// is persisted: the source marker plus the live worker list are re-derived
// from the cluster each time.
func (r *GPUPoolCompactionReconciler) evictSingleDefragPod(
	ctx context.Context,
	pool *tfv1.GPUPool,
	cand *defragCandidate,
	maxWorkerPerNode int,
	stats *defragRunStats,
	l logr.Logger,
) defragCandidateOutcome {
	minPodAge := defragMinPodAge(getDefragConfig(pool), l)
	if freshPod, ok := findFreshDefragWorker(time.Now(), minPodAge, cand.workerPods); ok {
		if stats != nil {
			stats.FreshPodSkips++
		}
		l.Info("skip node: contains fresh TF worker",
			"pod", freshPod.Namespace+"/"+freshPod.Name,
			"createdAt", freshPod.CreationTimestamp.Time,
			"minAge", minPodAge)
		return defragCandidateSkipped
	}

	if cand.aboveThreshold && !cand.poolHasReservedNode {
		// Its workers may only move onto reserved capacity and the pool has
		// none: no simulation, no event. The node may still be replaced.
		r.noteReplacementCandidate(cand, stats)
		return defragCandidateSkipped
	}

	simulate := r.simulateJointPlacement
	if r.defragSimulate != nil {
		simulate = r.defragSimulate
	}
	canRelocate, placementDiag, simErr := simulate(ctx, pool, cand, maxWorkerPerNode)
	if simErr != nil {
		l.Error(simErr, "joint placement simulation errored; abort candidate")
		r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventAbortNode, defragEventAbortNode,
			"node %s aborted: simulation error: %v", cand.nodeName, simErr)
		return defragCandidateAborted
	}
	if !canRelocate {
		if stats != nil {
			stats.UnmovableNodes++
		}
		r.noteReplacementCandidate(cand, stats)
		if cand.aboveThreshold {
			// A well-used node that finds no room on reserved capacity is the
			// normal case, not something to report for every node and step.
			l.V(4).Info("defrag: no room on reserved capacity for the workers of a node above the threshold")
			return defragCandidateSkipped
		}
		if placementDiag != nil {
			l.Info("defrag joint placement rejected candidate", "diagnostics", placementDiag.logFields())
		}
		summary := "current TF workers cannot be jointly placed on other nodes"
		if placementDiag != nil {
			summary = placementDiag.summary()
		}
		r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, defragEventSkipUnschedulable, defragEventSkipUnschedulable,
			"node %s skipped: %s", cand.nodeName, summary)
		return defragCandidateSkipped
	}

	// Recheck coverage after simulation for both fresh candidates and resumed
	// source nodes: workers and PDBs may have changed since candidate selection.
	if missingPod, pdbErr := r.findWorkerMissingPDB(ctx, cand.workerPods); pdbErr != nil {
		l.Error(pdbErr, "refresh PDB check failed; skip candidate")
		return defragCandidateSkipped
	} else if missingPod != nil {
		if stats != nil {
			stats.MissingPDBNodes++
		}
		r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventSkipMissingPDB, defragEventSkipMissingPDB,
			"node %s skipped from defrag after refresh: pod %s/%s has no PodDisruptionBudget covering it",
			cand.nodeName, missingPod.Namespace, missingPod.Name)
		return defragCandidateSkipped
	}
	pdbBlocked, pdbReason, err := r.checkDefragPDBPreflight(ctx, cand)
	if err != nil {
		if stats != nil {
			stats.EvictionFailures++
		}
		r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventAbortNode, defragEventAbortNode,
			"node %s: eviction preflight failed: %v", cand.nodeName, err)
		return defragCandidateAborted
	}
	if pdbBlocked {
		if stats != nil {
			stats.PDBBlockedNodes++
		}
		r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, defragEventSkipPDBBlocked, defragEventSkipPDBBlocked,
			"node %s skipped before eviction: %s", cand.nodeName, pdbReason)
		return defragCandidateSkipped
	}

	selected := selectDefragEvictionPod(cand.workerPods)
	if selected == nil {
		return defragCandidateSkipped
	}
	one := *cand
	one.workerPods = []*corev1.Pod{selected}
	if r.evictWorkerPods(ctx, pool, &one, stats, l) {
		return defragCandidateEvicted
	}
	// evictWorkerPods sets stats.DeadlineExceeded when ctx is done; surface
	// that as a deadline outcome (not an abort) so the loop closes the
	// campaign properly and we don't emit a misleading "eviction aborted"
	// event for what is really a timeout.
	if stats != nil && stats.DeadlineExceeded {
		return defragCandidateDeadline
	}
	r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventAbortNode, defragEventAbortNode,
		"node %s: eviction aborted", cand.nodeName)
	return defragCandidateAborted
}

// ----- simulation: joint placement using local budget -------------------

// nodeBudget is the simulation's virtual accounting per target node.
// totalGPUs / usedGPUs mirror countPoolGPUUsage so the monotonicity gate can
// require target utilization >= source. usedGPUs is mutated on commit so
// subsequent placements in the same step see the updated value.
type nodeBudget struct {
	gpus        map[string]*tfv1.GPU
	workerCount int
	nodeInfo    fwk.NodeInfo
	totalGPUs   int
	usedGPUs    int
	// reservedCapacity: the target runs on reserved capacity.
	reservedCapacity bool
}

func (r *GPUPoolCompactionReconciler) simulateJointPlacement(
	ctx context.Context,
	pool *tfv1.GPUPool,
	cand *defragCandidate,
	maxWorkerPerNode int,
) (bool, *defragPlacementDiagnostics, error) {
	fitAPI, ok := any(r.Scheduler).(schedulerFitPodAPI)
	if !ok {
		return false, nil, errors.New("scheduler vendor API mismatch: run go mod vendor && scripts/patch-scheduler.sh, then rebuild")
	}
	profileName := constants.SchedulerName
	if len(cand.workerPods) > 0 && cand.workerPods[0].Spec.SchedulerName != "" {
		profileName = cand.workerPods[0].Spec.SchedulerName
	}
	schedFramework := r.Scheduler.Profiles[profileName]
	if schedFramework == nil {
		return false, nil, fmt.Errorf("scheduler framework not found for scheduler %q", profileName)
	}
	if err := fitAPI.UpdateNodeInfoSnapshot(ctx); err != nil {
		return false, nil, fmt.Errorf("refresh scheduler snapshot before defrag simulation: %w", err)
	}

	capacityTypeAware := r.defragCapacityTypeAware()
	budget, accounting, exclusions := buildDefragNodeBudgets(
		pool.Name,
		cand.nodeName,
		r.Allocator.GetNodeGpuStore(),
		r.Allocator.GetNodeWorkerStoreSnapshot(),
		schedFramework.SnapshotSharedLister().NodeInfos(),
		r.defragEmptyTargetPolicy(cand, capacityTypeAware),
	)
	if !capacityTypeAware {
		for _, nb := range budget {
			nb.reservedCapacity = false
		}
	}
	diag := newDefragPlacementDiagnostics(cand.nodeName, profileName, sortedBudgetNodes(budget))
	diag.BudgetNodes = accounting
	diag.ExcludedNodes = exclusions
	if len(budget) == 0 {
		return false, diag, nil
	}

	for _, srcPod := range cand.workerPods {
		if ctxDone(ctx) {
			return false, diag, ctx.Err()
		}
		placed, err := r.placeSinglePod(ctx, fitAPI, srcPod, budget, maxWorkerPerNode, defragSourceOf(cand), diag)
		if err != nil {
			return false, diag, err
		}
		if !placed {
			return false, diag, nil
		}
	}
	return true, diag, nil
}

// placeSinglePod intersects scheduler-feasible nodes with the local budget
// and commits one virtual placement. (false, nil) is the "no fit" path that
// callers should treat as unmovable. source.utilization (0..100) gates
// targets to at-least-as-loaded ones; the gate reads the dynamic budget so
// prior placements within the same step are visible.
func (r *GPUPoolCompactionReconciler) placeSinglePod(
	ctx context.Context,
	fitAPI schedulerFitPodAPI,
	pod *corev1.Pod,
	budget map[string]*nodeBudget,
	maxWorkerPerNode int,
	source defragSource,
	diag *defragPlacementDiagnostics,
) (bool, error) {
	podCopy := cloneAsUnscheduledWorker(pod)
	if diag != nil {
		diag.startPod(podCopy)
	}

	fwkInstance := r.Scheduler.Profiles[podCopy.Spec.SchedulerName]
	if fwkInstance == nil {
		return false, fmt.Errorf("scheduler framework not found for scheduler %q", podCopy.Spec.SchedulerName)
	}

	state := newDefragSimulationState()

	// Index resources are target-specific during v1/v2 migration. Discover
	// candidates without them, then run the complete scheduler pre-filter and
	// filter chain again with the target-specific Pod below.
	discoveryPod := stripDefragIndexResources(podCopy)
	feasible, _, _, err := fitAPI.FindNodesThatFitPod(
		ctx,
		fwkInstance,
		state,
		&framework.QueuedPodInfo{PodInfo: &framework.PodInfo{Pod: discoveryPod}},
	)
	if err != nil {
		return false, fmt.Errorf("find feasible nodes: %w", err)
	}
	if diag != nil {
		diag.setFeasibleNodes(feasible)
		for _, reason := range schedulerSimulationFilterReasons(state) {
			diag.addSchedulerDetail(reason)
		}
		diag.markBudgetNotFeasible(budget, feasible)
	}
	if len(feasible) == 0 {
		return false, nil
	}

	req, msg, err := r.Allocator.ComposeAllocationRequest(podCopy)
	if err != nil {
		return false, fmt.Errorf("compose alloc request: %s: %w", msg, err)
	}
	podInfo, _ := framework.NewPodInfo(podCopy)

	var best *defragFitCandidate
	var bestScore int
	bestReserved := false

	for _, info := range feasible {
		cand := r.evalDefragTarget(ctx, fwkInstance, info, budget, req, podCopy, podInfo, maxWorkerPerNode, source, diag)
		if cand == nil {
			continue
		}
		nb := budget[cand.node]
		// Score the budget copies so tie-breaks reflect simulated state.
		score := 0
		for _, g := range cand.selected {
			if orig, ok := nb.gpus[g.Name]; ok {
				score += defragCompactScorer.Score(orig, false)
			}
		}
		if betterDefragTarget(nb.reservedCapacity, score, best != nil, bestReserved, bestScore) {
			best = cand
			bestScore = score
			bestReserved = nb.reservedCapacity
		}
	}

	if best == nil {
		return false, nil
	}

	nb := budget[best.node]
	applyGPUPlacementToBudget(nb, best.selected, req)
	nb.nodeInfo = best.nodeInfo
	nb.workerCount++
	return true, nil
}

type defragFitCandidate struct {
	node     string
	selected []*tfv1.GPU
	nodeInfo fwk.NodeInfo
}

// defragTargetDirectionGate decides whether workers may flow from the source
// node to the target, from what kind of capacity the two run on and how loaded
// they are. When they may not, it returns the diagnostics category and reason.
//
// Capacity type gate: workers never leave reserved capacity for a node billed
// by the hour. The reserved node costs the same empty or full, so the move
// would save nothing and keep the other node alive.
//
// Threshold gate: a source used above utilizationThresholdPercent is only a
// candidate because it is billed by the hour (see collectDefragCandidates), so
// its workers go onto reserved capacity or stay where they are.
//
// Monotonicity gate: workers may only flow toward at-least-as-loaded targets,
// evaluated against the dynamic budget. A move from another capacity type
// onto reserved capacity is exempt: the scheduler ranks the reserved node first
// whatever its load, and the two gates together still leave no cycle, as
// nothing flows back.
func defragTargetDirectionGate(source defragSource, target *nodeBudget) (category, reason string, ok bool) {
	if source.reservedCapacity && !target.reservedCapacity {
		return "capacity-type", "source runs on reserved capacity, target does not", false
	}
	if source.aboveThreshold && !target.reservedCapacity {
		return "utilization-threshold", "source is used above the defrag threshold, only reserved capacity may take its workers", false
	}
	ontoReserved := target.reservedCapacity && !source.reservedCapacity
	targetUtil := budgetUtilizationPercent(target)
	if !ontoReserved && targetUtil < source.utilization {
		return "monotonicity", fmt.Sprintf("targetUtil=%.2f sourceUtil=%.2f", targetUtil, source.utilization), false
	}
	return "", "", true
}

// betterDefragTarget reports whether a fitting target beats the best one found
// so far. A target on reserved capacity wins over any other, as it does in the
// scheduler that will place the replacement Pod; within the same kind the
// higher compact score wins.
func betterDefragTarget(reserved bool, score int, hasBest, bestReserved bool, bestScore int) bool {
	if !hasBest {
		return true
	}
	if reserved != bestReserved {
		return reserved
	}
	return score > bestScore
}

// defragSource is what target selection needs to know about the node being
// drained.
type defragSource struct {
	// utilization is the share of the node's pool GPUs that host a TF worker,
	// 0..100.
	utilization float64
	// reservedCapacity: the node runs on reserved capacity.
	reservedCapacity bool
	// aboveThreshold: the node is used above the defrag threshold.
	aboveThreshold bool
}

func defragSourceOf(cand *defragCandidate) defragSource {
	return defragSource{
		utilization:      cand.utilizationScore,
		reservedCapacity: cand.reservedCapacity,
		aboveThreshold:   cand.aboveThreshold,
	}
}

// defragEmptyTargetPolicy decides which empty nodes may receive workers of the
// candidate. An empty node is normally no target, because moving onto it only
// swaps which machine is occupied. The swap pays off when it takes workers
// off a node billed by the hour and puts them on reserved capacity that is
// paid for anyway, so that is allowed, unless compaction has already picked
// the reserved node for removal.
func (r *GPUPoolCompactionReconciler) defragEmptyTargetPolicy(cand *defragCandidate, capacityTypeAware bool) func(*corev1.Node) bool {
	if !capacityTypeAware || cand.reservedCapacity {
		return nil
	}
	return func(node *corev1.Node) bool {
		if !utils.IsReservedCapacityNode(node.Labels) {
			return false
		}
		_, markedForDeletion := r.markDeletionNodes[node.Name]
		return !markedForDeletion
	}
}

// evalDefragTarget evaluates one scheduler-feasible node as a relocation target
// for podCopy against the simulated budget, returning the fit (with its selected
// GPUs) or nil when the node is rejected. Rejections are recorded on diag (which
// tolerates a nil receiver).
func (r *GPUPoolCompactionReconciler) evalDefragTarget(
	ctx context.Context,
	fwkInstance framework.Framework,
	info fwk.NodeInfo,
	budget map[string]*nodeBudget,
	req *tfv1.AllocRequest,
	podCopy *corev1.Pod,
	podInfo fwk.PodInfo,
	maxWorkerPerNode int,
	source defragSource,
	diag *defragPlacementDiagnostics,
) *defragFitCandidate {
	node := info.Node()
	if node == nil {
		return nil
	}
	tgt := node.Name
	if tgt == "" {
		return nil
	}
	nb, ok := budget[tgt]
	if !ok {
		diag.reject(tgt, "not-in-budget", "scheduler feasible node is not a defrag budget target")
		return nil
	}

	if !targetAcceptsAnotherWorker(nb, maxWorkerPerNode) {
		diag.reject(tgt, "max-worker-per-node", fmt.Sprintf("workerCount=%d max=%d", nb.workerCount, maxWorkerPerNode))
		return nil
	}
	if category, reason, ok := defragTargetDirectionGate(source, nb); !ok {
		log.FromContext(ctx).V(5).Info("defrag reject target", "target", tgt, "category", category, "reason", reason)
		diag.reject(tgt, category, reason)
		return nil
	}
	targetPod, targetPodInfo := prepareDefragPodForTarget(podCopy, podInfo, nb.nodeInfo)
	candidateInfo := cloneNodeInfoWithVirtualPod(nb.nodeInfo, targetPodInfo)
	if ok, reason := virtualNodeAllocatableReason(candidateInfo); !ok {
		diag.reject(tgt, "virtual-node-resource", reason)
		return nil
	}
	// Re-run pre-filters and filters on the virtualized snapshot so every
	// scheduler plugin sees the target-specific Pod shape and prior placements.
	virtualState := newDefragSimulationState()
	preFilterResult, status, _ := fwkInstance.RunPreFilterPlugins(ctx, virtualState, targetPod)
	if status != nil && !status.IsSuccess() {
		diag.reject(tgt, "scheduler-prefilter", status.Message())
		return nil
	}
	if preFilterResult != nil && preFilterResult.NodeNames != nil && !preFilterResult.NodeNames.Has(tgt) {
		diag.reject(tgt, "scheduler-prefilter", "target excluded by pre-filter")
		return nil
	}
	if status := fwkInstance.RunFilterPluginsWithNominatedPods(ctx, virtualState, targetPod, candidateInfo); status != nil && !status.IsSuccess() {
		diag.reject(tgt, "scheduler-filter", status.Message())
		for _, reason := range schedulerSimulationFilterReasons(virtualState) {
			diag.addSchedulerDetail(reason)
		}
		return nil
	}

	gpuList := make([]*tfv1.GPU, 0, len(nb.gpus))
	for _, g := range nb.gpus {
		gpuList = append(gpuList, g)
	}
	filtered, _, ferr := r.Allocator.Filter(req, gpuList, true /* isSimulateSchedule */)
	if ferr != nil || len(filtered) == 0 || uint(len(filtered)) < req.Count {
		reason := fmt.Sprintf("filtered=%d required=%d", len(filtered), req.Count)
		if ferr != nil {
			reason = ferr.Error()
		}
		diag.reject(tgt, "allocator-filter", reason)
		return nil
	}

	selected, serr := r.Allocator.SelectFromStore(req, filtered, map[string]map[string]*tfv1.GPU{tgt: nb.gpus})
	if serr != nil || len(selected) != int(req.Count) {
		reason := fmt.Sprintf("selected=%d required=%d", len(selected), req.Count)
		if serr != nil {
			reason = serr.Error()
		}
		diag.reject(tgt, "allocator-select", reason)
		return nil
	}

	return &defragFitCandidate{node: tgt, selected: selected, nodeInfo: candidateInfo}
}

// targetAcceptsAnotherWorker mirrors CheckQuotaAndFilter
// (gpuallocator.go:1086 / :1271): allocator rejects when
// workerCounts >= max, so a node already AT cap cannot accept a new
// worker. Using `>=` here (not `>`) keeps the simulation honest:
// otherwise defrag would virtually place onto a full node, then real
// Assume() rejects, leaving stale source/evicted markers behind.
// maxWorkerPerNode <= 0 means "no cap configured".
func targetAcceptsAnotherWorker(nb *nodeBudget, maxWorkerPerNode int) bool {
	if nb == nil {
		return false
	}
	if maxWorkerPerNode <= 0 {
		return true
	}
	return nb.workerCount < maxWorkerPerNode
}

type defragPlacementDiagnostics struct {
	SourceNode     string
	Profile        string
	BudgetTargets  []string
	BudgetNodes    []defragBudgetNodeAccounting
	ExcludedNodes  []defragNodeExclusion
	PodDiagnostics []*defragPodPlacementDiagnostic
}

// defragBudgetNodeAccounting is the per-target GPU tally as the budget saw it.
// Free==0 while Dirty>0 is the tell-tale sign that unreported GPU status (not
// real occupancy) is what blocked a relocation.
type defragBudgetNodeAccounting struct {
	Node  string
	Total int
	Used  int
	Free  int
	Dirty int
}

// defragNodeExclusion records a target node that never entered the budget, so
// "230-113 not in budget" can be read back as a concrete reason instead of a
// silent gap.
type defragNodeExclusion struct {
	Node   string
	Reason string
}

type defragPodPlacementDiagnostic struct {
	Pod              string
	Request          string
	FeasibleNodes    []string
	SchedulerDetails []string
	Rejections       []defragTargetRejection
	SelectedTarget   string
}

type defragTargetRejection struct {
	Target string
	Stage  string
	Reason string
}

func newDefragPlacementDiagnostics(sourceNode, profile string, budgetTargets []string) *defragPlacementDiagnostics {
	return &defragPlacementDiagnostics{
		SourceNode:    sourceNode,
		Profile:       profile,
		BudgetTargets: append([]string(nil), budgetTargets...),
	}
}

func (d *defragPlacementDiagnostics) startPod(pod *corev1.Pod) {
	if d == nil || pod == nil {
		return
	}
	pd := &defragPodPlacementDiagnostic{
		Pod:     pod.Namespace + "/" + pod.Name,
		Request: defragPodRequestSummary(pod),
	}
	d.PodDiagnostics = append(d.PodDiagnostics, pd)
}

func (d *defragPlacementDiagnostics) currentPod() *defragPodPlacementDiagnostic {
	if d == nil || len(d.PodDiagnostics) == 0 {
		return nil
	}
	return d.PodDiagnostics[len(d.PodDiagnostics)-1]
}

func (d *defragPlacementDiagnostics) setFeasibleNodes(nodes []fwk.NodeInfo) {
	pd := d.currentPod()
	if pd == nil {
		return
	}
	pd.FeasibleNodes = nodeInfoNames(nodes)
}

func (d *defragPlacementDiagnostics) reject(target, stage, reason string) {
	if d == nil {
		return
	}
	pd := d.currentPod()
	if pd == nil {
		d.startPod(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "unknown", Name: "unknown"}})
		pd = d.currentPod()
	}
	pd.Rejections = append(pd.Rejections, defragTargetRejection{
		Target: target,
		Stage:  stage,
		Reason: truncateDiagnostic(reason, 180),
	})
}

// markBudgetNotFeasible records each budget target the scheduler did not return
// as feasible. This is the earliest place a dirty/unreported GPU shows up: the
// scheduler resource filter drops the node before defrag ever scores it, so
// without this the node just silently vanishes from the rejection trail.
func (d *defragPlacementDiagnostics) markBudgetNotFeasible(budget map[string]*nodeBudget, feasible []fwk.NodeInfo) {
	if d == nil || len(budget) == 0 {
		return
	}
	// feasible==0 is already reported as "feasible=0"; per-node rejects here
	// would just duplicate that signal once per budget node and bloat the log.
	if len(feasible) == 0 {
		return
	}
	feasibleSet := make(map[string]struct{}, len(feasible))
	for _, info := range feasible {
		if info != nil && info.Node() != nil {
			feasibleSet[info.Node().Name] = struct{}{}
		}
	}
	for _, node := range sortedBudgetNodes(budget) {
		if _, ok := feasibleSet[node]; !ok {
			d.reject(node, "scheduler-infeasible", "in budget but scheduler did not return node as feasible")
		}
	}
}

func (d *defragPlacementDiagnostics) addSchedulerDetail(reason string) {
	pd := d.currentPod()
	if pd == nil || reason == "" {
		return
	}
	pd.SchedulerDetails = append(pd.SchedulerDetails, truncateDiagnostic(reason, 180))
}

func (d *defragPlacementDiagnostics) summary() string {
	if d == nil {
		return "current TF workers cannot be jointly placed on other nodes"
	}
	pd := d.currentPod()
	if pd == nil {
		msg := fmt.Sprintf("current TF workers cannot be jointly placed; feasible=0 budgetTargets=%d", len(d.BudgetTargets))
		if exc := d.exclusionSummary(); exc != "" {
			msg += " excluded=" + exc
		}
		return msg
	}
	parts := []string{
		fmt.Sprintf("pod=%s", pd.Pod),
		fmt.Sprintf("feasible=%d", len(pd.FeasibleNodes)),
		fmt.Sprintf("budgetTargets=%d", len(d.BudgetTargets)),
	}
	rejects := make([]string, 0, min(4, len(pd.Rejections)))
	for i, rej := range pd.Rejections {
		if i >= 4 {
			break
		}
		rejects = append(rejects, fmt.Sprintf("%s:%s(%s)", rej.Target, rej.Stage, rej.Reason))
	}
	if len(rejects) > 0 {
		parts = append(parts, "topRejects="+strings.Join(rejects, ","))
	} else if len(pd.SchedulerDetails) > 0 {
		parts = append(parts, "scheduler="+strings.Join(pd.SchedulerDetails[:min(2, len(pd.SchedulerDetails))], ","))
	} else {
		parts = append(parts, "reason=no feasible defrag target")
	}
	if acct := d.budgetAccountingSummary(); acct != "" {
		parts = append(parts, "budget="+acct)
	}
	if exc := d.exclusionSummary(); exc != "" {
		parts = append(parts, "excluded="+exc)
	}
	return truncateDiagnostic(strings.Join(parts, " "), 900)
}

// budgetAccountingSummary renders up to 4 target GPU tallies, e.g.
// "node-b(t=8,u=4,f=0,d=4)". Free=0 with Dirty>0 points at unreported GPU
// status rather than real occupancy.
func (d *defragPlacementDiagnostics) budgetAccountingSummary() string {
	if d == nil || len(d.BudgetNodes) == 0 {
		return ""
	}
	out := make([]string, 0, min(4, len(d.BudgetNodes)))
	for i, a := range d.BudgetNodes {
		if i >= 4 {
			break
		}
		out = append(out, fmt.Sprintf("%s(t=%d,u=%d,f=%d,d=%d)", a.Node, a.Total, a.Used, a.Free, a.Dirty))
	}
	return strings.Join(out, ",")
}

func (d *defragPlacementDiagnostics) exclusionSummary() string {
	if d == nil || len(d.ExcludedNodes) == 0 {
		return ""
	}
	out := make([]string, 0, min(4, len(d.ExcludedNodes)))
	for i, e := range d.ExcludedNodes {
		if i >= 4 {
			break
		}
		out = append(out, fmt.Sprintf("%s(%s)", e.Node, e.Reason))
	}
	return strings.Join(out, ",")
}

func (d *defragPlacementDiagnostics) logFields() map[string]any {
	if d == nil {
		return nil
	}
	return map[string]any{
		"sourceNode": d.SourceNode,
		"profile":    d.Profile,
		// budgetTargets is omitted: it's the same node names already
		// present as the "Node" field of each budgetNodes entry.
		"budgetNodes":    d.BudgetNodes,
		"excludedNodes":  d.excludedNodesByReason(),
		"podDiagnostics": d.logPodDiagnostics(),
	}
}

// groupByReason collapses same-reason entries (e.g. dozens of nodes deleted
// in one node-churn event, all "not in scheduler snapshot") into one entry
// with a node-name list, instead of repeating the reason text per node.
func groupByReason(node, reason string, into map[string][]string) {
	into[reason] = append(into[reason], node)
}

func (d *defragPlacementDiagnostics) excludedNodesByReason() map[string][]string {
	if d == nil || len(d.ExcludedNodes) == 0 {
		return nil
	}
	grouped := make(map[string][]string)
	for _, e := range d.ExcludedNodes {
		groupByReason(e.Node, e.Reason, grouped)
	}
	for reason := range grouped {
		sort.Strings(grouped[reason])
	}
	return grouped
}

// logPodDiagnostics renders PodDiagnostics for logging with Rejections
// grouped by "stage: reason" the same way excludedNodesByReason groups
// ExcludedNodes: most rejected targets for a given pod share the identical
// stage/reason (e.g. "scheduler-infeasible: in budget but scheduler did not
// return node as feasible") and only differ by which node they targeted.
func (d *defragPlacementDiagnostics) logPodDiagnostics() []map[string]any {
	if d == nil || len(d.PodDiagnostics) == 0 {
		return nil
	}
	out := make([]map[string]any, 0, len(d.PodDiagnostics))
	for _, pd := range d.PodDiagnostics {
		if pd == nil {
			continue
		}
		rejections := make(map[string][]string, len(pd.Rejections))
		for _, r := range pd.Rejections {
			groupByReason(r.Target, r.Stage+": "+r.Reason, rejections)
		}
		for reason := range rejections {
			sort.Strings(rejections[reason])
		}
		out = append(out, map[string]any{
			"pod":              pd.Pod,
			"request":          pd.Request,
			"feasibleNodes":    pd.FeasibleNodes,
			"schedulerDetails": pd.SchedulerDetails,
			"rejections":       rejections,
			"selectedTarget":   pd.SelectedTarget,
		})
	}
	return out
}

func defragPodRequestSummary(pod *corev1.Pod) string {
	if pod == nil {
		return ""
	}
	parts := []string{}
	if v := pod.Annotations[constants.GpuPoolKey]; v != "" {
		parts = append(parts, "pool="+v)
	}
	if v := pod.Annotations[constants.GpuCountAnnotation]; v != "" {
		parts = append(parts, "gpuCount="+v)
	}
	if v := pod.Annotations[constants.ComputeRequestAnnotation]; v != "" {
		parts = append(parts, "computePercent="+v)
	}
	if v := pod.Annotations[constants.TFLOPSRequestAnnotation]; v != "" {
		parts = append(parts, "tflops="+v)
	}
	if v := pod.Annotations[constants.VRAMRequestAnnotation]; v != "" {
		parts = append(parts, "vram="+v)
	}
	return strings.Join(parts, " ")
}

func sortedBudgetNodes(budget map[string]*nodeBudget) []string {
	nodes := make([]string, 0, len(budget))
	for node := range budget {
		nodes = append(nodes, node)
	}
	sort.Strings(nodes)
	return nodes
}

func nodeInfoNames(nodes []fwk.NodeInfo) []string {
	names := make([]string, 0, len(nodes))
	for _, info := range nodes {
		if info == nil || info.Node() == nil || info.Node().Name == "" {
			continue
		}
		names = append(names, info.Node().Name)
	}
	sort.Strings(names)
	return names
}

func schedulerSimulationFilterReasons(state fwk.CycleState) []string {
	if state == nil {
		return nil
	}
	data, err := state.Read(fwk.StateKey(constants.SchedulerSimulationKey))
	if err != nil || data == nil {
		return nil
	}
	detail, ok := data.(*gpuallocator.SimulateSchedulingFilterDetail)
	if !ok || detail == nil {
		return nil
	}
	out := make([]string, 0, len(detail.FilterStageDetails))
	for _, fd := range detail.FilterStageDetails {
		out = append(out, fmt.Sprintf("%s before=%d after=%d diff=%d", fd.FilterName, len(fd.Before), len(fd.After), fd.Diff))
	}
	return out
}

func truncateDiagnostic(s string, maxLen int) string {
	s = strings.TrimSpace(s)
	if maxLen <= 0 || len(s) <= maxLen {
		return s
	}
	return s[:maxLen-3] + "..."
}

// applyGPUPlacementToBudget subtracts req from each selected GPU and bumps
// nb.usedGPUs on each "fully free -> partially used" transition, keeping
// the budget aligned with countPoolGPUUsage.
func applyGPUPlacementToBudget(nb *nodeBudget, selected []*tfv1.GPU, req *tfv1.AllocRequest) {
	if nb == nil {
		return
	}
	for _, g := range selected {
		live := nb.gpus[g.Name]
		if live == nil || live.Status.Available == nil {
			continue
		}
		wasFree := isGPUFullyAvailable(live)
		subtractGPURequest(live, req)
		if live.Status.IsolationPolicy == tfv1.IsolationModePolicyDynamic && live.Status.ActiveIsolationMode == "" {
			live.Status.ActiveIsolationMode = req.Isolation
		}
		if wasFree && !isGPUFullyAvailable(live) {
			nb.usedGPUs++
		}
	}
}

// cloneAsUnscheduledWorker returns a deep copy with allocator-assigned
// scheduling state cleared so the scheduler treats it as a fresh candidate.
func cloneAsUnscheduledWorker(pod *corev1.Pod) *corev1.Pod {
	podCopy := pod.DeepCopy()
	podCopy.Spec.NodeName = ""
	podCopy.Status.NominatedNodeName = ""
	if podCopy.Annotations != nil {
		delete(podCopy.Annotations, constants.GPUDeviceIDsAnnotation)
		delete(podCopy.Annotations, constants.ContainerGPUsAnnotation)
	}
	return podCopy
}

func newDefragSimulationState() fwk.CycleState {
	state := framework.NewCycleState()
	state.SetRecordPluginMetrics(false)
	state.Write(framework.PodsToActivateKey, framework.NewPodsToActivate())
	state.Write(fwk.StateKey(constants.SchedulerSimulationKey), &gpuallocator.SimulateSchedulingFilterDetail{
		FilterStageDetails: []filter.FilterDetail{},
	})
	return state
}

// prepareDefragPodForTarget models the Pod that admission will recreate on a
// v2 node. Running v1/v2 workers keep their current claim, but a recreated
// worker receives an unknown v2 bucket claim. v1-only targets keep the
// original Pod shape so v1 and v2 nodes can coexist during the upgrade.
func prepareDefragPodForTarget(pod *corev1.Pod, podInfo fwk.PodInfo, nodeInfo fwk.NodeInfo) (*corev1.Pod, fwk.PodInfo) {
	if pod == nil || podInfo == nil || !hasCompleteV2IndexAllocatable(nodeInfo) {
		return pod, podInfo
	}

	normalized := pod.DeepCopy()
	if !normalizePodIndexResourcesForV2(normalized) {
		return pod, podInfo
	}
	normalizedInfo, err := framework.NewPodInfo(normalized)
	if err != nil {
		return nil, nil
	}
	return normalized, normalizedInfo
}

func normalizePodIndexResourcesForV2(pod *corev1.Pod) bool {
	if pod == nil {
		return false
	}
	hasIndex := false
	for _, container := range pod.Spec.Containers {
		for _, claims := range []*corev1.ResourceList{&container.Resources.Requests, &container.Resources.Limits} {
			for name := range *claims {
				if isPodIndexResource(name) {
					hasIndex = true
				}
			}
		}
	}
	if !hasIndex {
		return false
	}

	for i := range pod.Spec.Containers {
		resources := &pod.Spec.Containers[i].Resources
		containerHasIndex := false
		for _, claims := range []*corev1.ResourceList{&resources.Requests, &resources.Limits} {
			for name := range *claims {
				if isPodIndexResource(name) {
					containerHasIndex = true
					delete(*claims, name)
				}
			}
		}
		if containerHasIndex {
			setV2PodIndexResources(&resources.Requests)
			setV2PodIndexResources(&resources.Limits)
		}
	}
	return true
}

func setV2PodIndexResources(resources *corev1.ResourceList) {
	if *resources == nil {
		*resources = make(corev1.ResourceList)
	}
	// The replacement index is assigned after admission. Claim the maximum
	// amount in every bucket so placement is safe for any assigned bucket.
	quantity := *resource.NewQuantity(int64(constants.IndexModLength), resource.DecimalSI)
	for i := 0; i < constants.IndexKeyLength; i++ {
		(*resources)[v2PodIndexResource(i)] = quantity
	}
}

func isPodIndexResource(name corev1.ResourceName) bool {
	return name == corev1.ResourceName(constants.PodIndexAnnotation) || isV2PodIndexResource(name)
}

func isV2PodIndexResource(name corev1.ResourceName) bool {
	return strings.HasPrefix(string(name), constants.PodIndexAnnotation+constants.PodIndexDelimiter)
}

func stripDefragIndexResources(pod *corev1.Pod) *corev1.Pod {
	copy := pod.DeepCopy()
	for i := range copy.Spec.Containers {
		resources := &copy.Spec.Containers[i].Resources
		for _, claims := range []*corev1.ResourceList{&resources.Requests, &resources.Limits} {
			for name := range *claims {
				if isPodIndexResource(name) {
					delete(*claims, name)
				}
			}
		}
	}
	return copy
}

func hasCompleteV2IndexAllocatable(nodeInfo fwk.NodeInfo) bool {
	if nodeInfo == nil || nodeInfo.GetAllocatable() == nil {
		return false
	}
	resources := nodeInfo.GetAllocatable().GetScalarResources()
	for i := 0; i < constants.IndexKeyLength; i++ {
		if _, ok := resources[v2PodIndexResource(i)]; !ok {
			return false
		}
	}
	return true
}

func v2PodIndexResource(index int) corev1.ResourceName {
	return corev1.ResourceName(fmt.Sprintf("%s%s%x", constants.PodIndexAnnotation, constants.PodIndexDelimiter, index))
}

func cloneNodeInfoWithVirtualPod(nodeInfo fwk.NodeInfo, podInfo fwk.PodInfo) fwk.NodeInfo {
	if nodeInfo == nil || podInfo == nil {
		return nil
	}
	virtualNode := nodeInfo.Snapshot()
	virtualNode.AddPodInfo(podInfo)
	return virtualNode
}

func fitsVirtualNodeAllocatable(nodeInfo fwk.NodeInfo) bool {
	ok, _ := virtualNodeAllocatableReason(nodeInfo)
	return ok
}

func virtualNodeAllocatableReason(nodeInfo fwk.NodeInfo) (bool, string) {
	if nodeInfo == nil {
		return false, "nodeInfo is nil"
	}
	requested := nodeInfo.GetRequested()
	allocatable := nodeInfo.GetAllocatable()
	if requested.GetMilliCPU() > allocatable.GetMilliCPU() {
		return false, fmt.Sprintf("cpu requested=%dm allocatable=%dm", requested.GetMilliCPU(), allocatable.GetMilliCPU())
	}
	if requested.GetMemory() > allocatable.GetMemory() {
		return false, fmt.Sprintf("memory requested=%d allocatable=%d", requested.GetMemory(), allocatable.GetMemory())
	}
	if requested.GetEphemeralStorage() > allocatable.GetEphemeralStorage() {
		return false, fmt.Sprintf("ephemeral-storage requested=%d allocatable=%d", requested.GetEphemeralStorage(), allocatable.GetEphemeralStorage())
	}
	if allocatable.GetAllowedPodNumber() > 0 && len(nodeInfo.GetPods()) > allocatable.GetAllowedPodNumber() {
		return false, fmt.Sprintf("pods requested=%d allocatable=%d", len(nodeInfo.GetPods()), allocatable.GetAllowedPodNumber())
	}
	legacyResource := corev1.ResourceName(constants.PodIndexAnnotation)
	// A v2 node no longer advertises the legacy key. Existing v1 workers can
	// remain bound to it, so their stale claim must not block a v2 simulation.
	ignoreLegacyResource := hasCompleteV2IndexAllocatable(nodeInfo)
	for name, qty := range requested.GetScalarResources() {
		if ignoreLegacyResource && name == legacyResource {
			continue
		}
		if qty > allocatable.GetScalarResources()[name] {
			return false, fmt.Sprintf("%s requested=%d allocatable=%d", name, qty, allocatable.GetScalarResources()[name])
		}
	}
	return true, ""
}

func buildDefragNodeBudgets(
	poolName string,
	sourceNode string,
	nodeGpuStore map[string]map[string]*tfv1.GPU,
	nodeWorkerStore map[string]map[types.NamespacedName]struct{},
	nodeInfoLister fwk.NodeInfoLister,
	allowEmptyTarget func(*corev1.Node) bool,
) (map[string]*nodeBudget, []defragBudgetNodeAccounting, []defragNodeExclusion) {
	budget := make(map[string]*nodeBudget, len(nodeGpuStore))
	var accounting []defragBudgetNodeAccounting
	var exclusions []defragNodeExclusion
	exclude := func(node, reason string) {
		exclusions = append(exclusions, defragNodeExclusion{Node: node, Reason: reason})
	}
	for nodeName, gpus := range nodeGpuStore {
		if nodeName == sourceNode {
			continue
		}
		nodeInfo, err := nodeInfoLister.Get(nodeName)
		if err != nil {
			// Allocator state can briefly outlive scheduler cache for
			// deleted nodes; drop only this target, not the candidate.
			// err.Error() just repeats nodeName ("nodeinfo not found for
			// node name ..."), which is already in the Node field below,
			// so it's dropped here to keep the (often long) exclusion
			// list from duplicating it per entry.
			exclude(nodeName, "not in scheduler snapshot")
			continue
		}
		node := nodeInfo.Node()
		if node == nil {
			exclude(nodeName, "nil node in scheduler snapshot")
			continue
		} else if node.Labels[constants.NodeDeletionMark] == constants.TrueStringValue {
			exclude(nodeName, "deletion-marked")
			continue
		} else if node.Labels[constants.DefragSourceNodeLabel] == constants.TrueStringValue {
			exclude(nodeName, "defrag-source-marked")
			continue
		}

		copied := make(map[string]*tfv1.GPU, len(gpus))
		dirty := 0
		for name, g := range gpus {
			if g == nil {
				continue
			}
			if g.Labels[constants.GpuPoolKey] != poolName {
				continue
			}
			if g.Status.Available == nil || g.Status.Capacity == nil {
				// Present but unreported: excluded from the tally by
				// countPoolGPUUsage and dropped by the resource filter, so a
				// free-but-dirty GPU silently shrinks placeable capacity.
				dirty++
			}
			copied[name] = g.DeepCopy()
		}
		if len(copied) == 0 {
			exclude(nodeName, "no pool GPUs (label mismatch)")
			continue
		}
		total, used := countPoolGPUUsage(copied, poolName)
		// Skip fully empty target nodes: relocating onto one swaps which
		// machine is occupied without reducing total occupancy. Strategy
		// #1 owns reclaiming empty nodes, defrag stays out of its way.
		// allowEmptyTarget names the exception, see defragEmptyTargetPolicy.
		if used == 0 && (allowEmptyTarget == nil || !allowEmptyTarget(node)) {
			exclude(nodeName, fmt.Sprintf("empty node (t=%d,u=0,f=%d,d=%d)", total, total, dirty))
			continue
		}
		accounting = append(accounting, defragBudgetNodeAccounting{
			Node:  nodeName,
			Total: total,
			Used:  used,
			Free:  total - used,
			Dirty: dirty,
		})
		budget[nodeName] = &nodeBudget{
			gpus:        copied,
			workerCount: len(nodeWorkerStore[nodeName]),
			nodeInfo:    nodeInfo.Snapshot(),
			totalGPUs:   total,
			usedGPUs:    used,

			reservedCapacity: utils.IsReservedCapacityNode(node.Labels),
		}
	}
	return budget, accounting, exclusions
}

func (r *GPUPoolCompactionReconciler) currentNodeWorkerPods(ctx context.Context, nodeName string) ([]*corev1.Pod, error) {
	if r.Allocator == nil {
		return nil, errors.New("allocator is nil")
	}
	return r.listNodeWorkerPods(ctx, nodeName, r.Allocator.GetNodeWorkerStoreSnapshot()[nodeName])
}

// nodeHasNativeGPUPod reports whether any non-TF-worker pod on the node
// requests native GPU resources (nvidia.com/gpu / amd.com/gpu). Such nodes
// cannot be drained empty by defrag, so Strategy #1 will never reclaim
// them; relocating their TF workers would only churn the workload.
func (r *GPUPoolCompactionReconciler) nodeHasNativeGPUPod(ctx context.Context, nodeName string) (bool, *corev1.Pod, error) {
	if nodeName == "" {
		return false, nil, nil
	}
	podList := &corev1.PodList{}
	if err := r.List(ctx, podList, client.MatchingFields{constants.NodeNameFieldRef: nodeName}); err != nil {
		return false, nil, fmt.Errorf("list pods on node %s: %w", nodeName, err)
	}
	for i := range podList.Items {
		pod := &podList.Items[i]
		if !pod.DeletionTimestamp.IsZero() {
			continue
		}
		if utils.IsTensorFusionWorker(pod) {
			continue
		}
		if utils.HasGPUResourceRequest(pod) {
			return true, pod, nil
		}
	}
	return false, nil, nil
}

func findFreshDefragWorker(
	now time.Time,
	minAge time.Duration,
	pods []*corev1.Pod,
) (*corev1.Pod, bool) {
	if minAge <= 0 {
		return nil, false
	}
	for _, p := range pods {
		if p == nil || p.CreationTimestamp.IsZero() {
			continue
		}
		if now.Sub(p.CreationTimestamp.Time) < minAge {
			return p, true
		}
	}
	return nil, false
}

// subtractGPURequest performs the per-GPU resource subtraction math used by
// the defrag node-budget simulation. It operates on a caller-owned GPU
// snapshot, NOT on allocator state — defrag only needs to predict whether a
// placement would fit, without committing it. The arithmetic intentionally
// mirrors the math inside GpuAllocator.Commit / Bind so the predicted budget
// matches what those would do at real bind time.
func subtractGPURequest(gpu *tfv1.GPU, req *tfv1.AllocRequest) {
	if gpu == nil || gpu.Status.Available == nil || gpu.Status.Capacity == nil {
		return
	}
	if req.Isolation == tfv1.IsolationModeShared {
		gpu.Status.Available.Tflops = resource.Quantity{}
		gpu.Status.Available.Vram = resource.Quantity{}
		return
	}
	if !req.Request.ComputePercent.IsZero() {
		t := utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, req.Request)
		if t != nil {
			gpu.Status.Available.Tflops.Sub(*t)
		}
	} else {
		gpu.Status.Available.Tflops.Sub(req.Request.Tflops)
	}
	gpu.Status.Available.Vram.Sub(req.Request.Vram)
}

// ----- eviction ---------------------------------------------------------

// pdbSelectorMode picks the policy for PDBs with empty / match-everything
// selectors. Both modes exist because K8s' LabelSelectorAsSelector(nil)
// defaults to "matches everything", which is unsafe in our context.
type pdbSelectorMode int

const (
	// Skip empty selectors entirely (used by the "every pod must be
	// covered by a real PDB" precheck so misconfigured PDBs are not
	// trusted as guardrails).
	pdbRequireExplicitSelector pdbSelectorMode = iota
	// Rewrite empty selectors to labels.Nothing() (used by the "is
	// anyone blocking eviction" runtime check so an empty PDB never
	// falsely blocks an unrelated pod).
	pdbTreatEmptyAsMatchNothing
)

// forEachMatchingPDB caches PDBs per namespace and calls fn for each
// (pod, matched PDB) pair. fn returning stop=true halts iteration.
func (r *GPUPoolCompactionReconciler) forEachMatchingPDB(
	ctx context.Context,
	pods []*corev1.Pod,
	mode pdbSelectorMode,
	fn func(pod *corev1.Pod, pdb *policyv1.PodDisruptionBudget) (stop bool),
) (matched map[types.NamespacedName]bool, err error) {
	if r.KubeClient == nil {
		return nil, errors.New("kube client is nil")
	}
	matched = map[types.NamespacedName]bool{}
	pdbsByNamespace := map[string][]policyv1.PodDisruptionBudget{}

	for _, pod := range pods {
		if pod == nil {
			continue
		}
		if pod.Namespace == "" {
			return nil, fmt.Errorf("pod %s has empty namespace", pod.Name)
		}
		pdbs, ok := pdbsByNamespace[pod.Namespace]
		if !ok {
			list, listErr := r.KubeClient.PolicyV1().
				PodDisruptionBudgets(pod.Namespace).
				List(ctx, metav1.ListOptions{})
			if listErr != nil {
				return nil, fmt.Errorf("list PDBs for namespace %s: %w", pod.Namespace, listErr)
			}
			pdbs = list.Items
			pdbsByNamespace[pod.Namespace] = pdbs
		}

		for i := range pdbs {
			pdb := &pdbs[i]
			selector, selErr := pdbSelectorFor(pdb, mode)
			if selErr != nil {
				return nil, selErr
			}
			if selector == nil || !selector.Matches(labels.Set(pod.Labels)) {
				continue
			}
			matched[types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}] = true
			if fn != nil && fn(pod, pdb) {
				return matched, nil
			}
		}
	}
	return matched, nil
}

func pdbSelectorFor(pdb *policyv1.PodDisruptionBudget, mode pdbSelectorMode) (labels.Selector, error) {
	sel := pdb.Spec.Selector
	empty := sel == nil || (len(sel.MatchLabels) == 0 && len(sel.MatchExpressions) == 0)
	switch mode {
	case pdbRequireExplicitSelector:
		if empty {
			return nil, nil
		}
	case pdbTreatEmptyAsMatchNothing:
		if empty {
			return labels.Nothing(), nil
		}
	}
	selector, err := metav1.LabelSelectorAsSelector(sel)
	if err != nil {
		return nil, fmt.Errorf("parse PDB selector %s/%s: %w", pdb.Namespace, pdb.Name, err)
	}
	return selector, nil
}

// findWorkerMissingPDB returns the first worker pod that no explicit-selector
// PDB covers. Empty / match-everything selectors are treated as missing.
func (r *GPUPoolCompactionReconciler) findWorkerMissingPDB(
	ctx context.Context,
	pods []*corev1.Pod,
) (*corev1.Pod, error) {
	matched, err := r.forEachMatchingPDB(ctx, pods, pdbRequireExplicitSelector, nil)
	if err != nil {
		return nil, err
	}
	for _, pod := range pods {
		if pod == nil {
			continue
		}
		if !matched[types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}] {
			return pod, nil
		}
	}
	return nil, nil
}

// checkDefragPDBPreflight returns (blocked, reason) when any worker pod is
// covered by a PDB whose DisruptionsAllowed has hit zero.
func (r *GPUPoolCompactionReconciler) checkDefragPDBPreflight(
	ctx context.Context,
	cand *defragCandidate,
) (bool, string, error) {
	var (
		blocked bool
		reason  string
	)
	_, err := r.forEachMatchingPDB(ctx, cand.workerPods, pdbTreatEmptyAsMatchNothing,
		func(pod *corev1.Pod, pdb *policyv1.PodDisruptionBudget) bool {
			if pdb.Status.DisruptionsAllowed > 0 {
				return false
			}
			blocked = true
			reason = fmt.Sprintf(
				"pod %s/%s is blocked by PDB %s/%s: disruptionsAllowed=%d",
				pod.Namespace, pod.Name, pdb.Namespace, pdb.Name, pdb.Status.DisruptionsAllowed,
			)
			return true
		})
	if err != nil {
		return false, "", err
	}
	return blocked, reason, nil
}

func (r *GPUPoolCompactionReconciler) evictWorkerPods(
	ctx context.Context,
	pool *tfv1.GPUPool,
	cand *defragCandidate,
	stats *defragRunStats,
	logger interface {
		Info(string, ...any)
		Error(error, string, ...any)
	},
) bool {
	if ctxDone(ctx) {
		stats.DeadlineExceeded = true
		return false
	}
	if err := r.markNodeDefragSource(ctx, pool.Name, cand.nodeName, cand.aboveThreshold); err != nil {
		stats.EvictionFailures++
		r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventPodEvictFailed, defragEventPodEvictFailed,
			"failed to mark node %s as defrag source: %v (node eviction aborted)", cand.nodeName, err)
		logger.Error(err, "failed to mark defrag source node; aborting node eviction", "node", cand.nodeName)
		return false
	}
	// The deferred clear only fires when nothing was evicted (otherwise
	// the marker must stay to guard already-evicted pods). suppressDeferred
	// covers branches that already cleared the marker themselves.
	var anySuccess, suppressDeferred bool
	defer func() {
		if anySuccess || suppressDeferred {
			return
		}
		if clearErr := r.clearNodeDefragSourceMarker(context.Background(), cand.nodeName); clearErr != nil {
			logger.Error(clearErr, "failed to clear unused defrag source node marker", "node", cand.nodeName)
		}
	}()

	for _, pod := range cand.workerPods {
		if ctxDone(ctx) {
			stats.DeadlineExceeded = true
			return false
		}
		eviction := &policyv1.Eviction{
			ObjectMeta: metav1.ObjectMeta{Name: pod.Name, Namespace: pod.Namespace},
		}
		if pod.UID != "" {
			uid := pod.UID
			eviction.DeleteOptions = &metav1.DeleteOptions{
				Preconditions: &metav1.Preconditions{UID: &uid},
			}
		}
		err := r.KubeClient.CoreV1().Pods(pod.Namespace).EvictV1(ctx, eviction)

		if err == nil {
			anySuccess = true
			// Detach from ctx so a parent deadline expiring between Evict
			// and Patch does not leave the just-evicted pod untracked.
			markCtx, markCancel := context.WithTimeout(context.Background(), defragStatusPersistTimeout)
			markErr := r.markPodDefragEvicted(markCtx, pool.Name, pod)
			markCancel()
			if markErr != nil {
				stats.EvictionFailures++
				r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventPodEvictFailed, defragEventPodEvictFailed,
					"evicted pod %s/%s on node %s but failed to mark defrag label: %v (node eviction aborted)",
					pod.Namespace, pod.Name, cand.nodeName, markErr)
				logger.Error(markErr, "failed to mark evicted pod; aborting remaining pods on node",
					"pod", pod.Namespace+"/"+pod.Name, "node", cand.nodeName)
				return false
			}
			stats.EvictedPods++
			r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, defragEventPodEvicted, defragEventPodEvicted,
				"evicted pod %s/%s on node %s for defrag", pod.Namespace, pod.Name, cand.nodeName)
			continue
		}
		if apierrors.IsNotFound(err) {
			anySuccess = true
			stats.EvictedPods++
			continue
		}

		// Retryable failures (PDB contention, API timeout, 5xx) must keep
		// the source marker so the next reconcile retries instead of
		// abandoning the node or double-evicting.
		if isRetryableDefragEvictionError(err) {
			stats.EvictionFailures++
			r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventPodEvictFailed, defragEventPodEvictFailed,
				"eviction deferred for pod %s/%s on node %s: %v (will retry)",
				pod.Namespace, pod.Name, cand.nodeName, err)
			logger.Error(err, "retryable eviction error; keeping source marker",
				"pod", pod.Namespace+"/"+pod.Name, "node", cand.nodeName)
			suppressDeferred = true
			return false
		}

		// EvictV1 refused by api-server (webhook, finalizer, permanent
		// parameter/permission error). Mark evict-skip so this node is left
		// alone next step, and release the source marker so any
		// already-evicted pods can be rescheduled normally.
		stats.EvictionFailures++
		r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventPodEvictFailed, defragEventPodEvictFailed,
			"failed to evict pod %s/%s on node %s: %v (node eviction aborted)",
			pod.Namespace, pod.Name, cand.nodeName, err)
		logger.Error(err, "eviction failed; aborting remaining pods on node",
			"pod", pod.Namespace+"/"+pod.Name, "node", cand.nodeName)

		reason := fmt.Sprintf("evict pod %s/%s failed: %v", pod.Namespace, pod.Name, err)
		if skipErr := r.markNodeDefragEvictSkip(ctx, pool.Name, cand.nodeName, reason); skipErr != nil {
			logger.Error(skipErr, "failed to mark node defrag evict-skip", "node", cand.nodeName)
		} else {
			r.Recorder.Eventf(pool, nil, corev1.EventTypeWarning, defragEventEvictSkip, defragEventEvictSkip,
				"node %s added to defrag evict-skip list after eviction failure: %v", cand.nodeName, err)
		}
		if clearErr := r.clearNodeDefragSourceMarker(context.Background(), cand.nodeName); clearErr != nil {
			logger.Error(clearErr, "failed to clear source marker after evict-skip", "node", cand.nodeName)
		}
		suppressDeferred = true
		return false
	}
	return true
}

// isRetryableDefragEvictionError reports whether an Eviction API failure is
// transient and should keep the same target instead of marking the node
// evict-skip. PDB contention (429), API timeouts and 5xx responses are all
// retryable; permanent webhook/finalizer/parameter errors are not.
func isRetryableDefragEvictionError(err error) bool {
	if err == nil {
		return false
	}
	if apierrors.IsTooManyRequests(err) ||
		apierrors.IsTimeout(err) ||
		apierrors.IsServerTimeout(err) ||
		apierrors.IsInternalError(err) ||
		apierrors.IsServiceUnavailable(err) ||
		apierrors.IsConflict(err) {
		return true
	}
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
		return true
	}
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}

// ----- marker helpers ---------------------------------------------------

// markerSpec captures one defrag marker's label + annotation contract.
// reasonAnno is optional and only carried by the evict-skip marker.
type markerSpec struct {
	label      string
	poolAnno   string
	sinceAnno  string
	reasonAnno string
}

// defragSourceTargetAnnotation records on a defrag source node which targets
// its drain was planned for, so that a drain resumed by a later reconcile
// follows the same rule. The only value is defragSourceTargetReserved: the
// node was picked above the utilization threshold and its workers move onto
// reserved capacity only. Without the annotation the drain is an ordinary one.
// constants.Domain is a variable, so this is too; it is never assigned.
var defragSourceTargetAnnotation = constants.Domain + "/defrag-source-target"

const defragSourceTargetReserved = "reserved"

var (
	sourceNodeMarker = markerSpec{
		label:      constants.DefragSourceNodeLabel,
		poolAnno:   constants.DefragSourceNodePoolAnnotation,
		sinceAnno:  constants.DefragSourceNodeSinceAnnotation,
		reasonAnno: defragSourceTargetAnnotation,
	}
	evictSkipMarker = markerSpec{
		label:      constants.DefragEvictSkipNodeLabel,
		poolAnno:   constants.DefragEvictSkipNodePoolAnnotation,
		sinceAnno:  constants.DefragEvictSkipNodeSinceAnnotation,
		reasonAnno: constants.DefragEvictSkipNodeReasonAnnotation,
	}
	evictedPodMarker = markerSpec{
		label:     constants.DefragEvictedPodLabel,
		poolAnno:  constants.DefragEvictedPodPoolAnnotation,
		sinceAnno: constants.DefragEvictedPodSinceAnnotation,
	}
)

func (m markerSpec) belongsToPool(obj metav1.Object, poolName string) bool {
	if obj == nil || poolName == "" {
		return false
	}
	annos := obj.GetAnnotations()
	if annos == nil {
		return false
	}
	return annos[m.poolAnno] == poolName
}

func (m markerSpec) markPatch(poolName, reason string) ([]byte, error) {
	annotations := map[string]any{
		m.poolAnno:  poolName,
		m.sinceAnno: time.Now().Format(time.RFC3339),
	}
	if m.reasonAnno != "" && reason != "" {
		const maxReasonLen = 256
		if len(reason) > maxReasonLen {
			reason = reason[:maxReasonLen]
		}
		annotations[m.reasonAnno] = reason
	}
	return metadataMergePatch(
		map[string]any{m.label: constants.TrueStringValue},
		annotations,
	)
}

func (m markerSpec) clearPatch() ([]byte, error) {
	annotations := map[string]any{
		m.poolAnno:  nil,
		m.sinceAnno: nil,
	}
	if m.reasonAnno != "" {
		annotations[m.reasonAnno] = nil
	}
	return metadataMergePatch(
		map[string]any{m.label: nil},
		annotations,
	)
}

func (r *GPUPoolCompactionReconciler) markNode(ctx context.Context, m markerSpec, nodeName, poolName, reason string) error {
	if r.Client == nil {
		return errors.New("controller client is nil")
	}
	if nodeName == "" {
		return errors.New("node name is empty")
	}
	raw, err := m.markPatch(poolName, reason)
	if err != nil {
		return err
	}
	return r.Patch(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: nodeName}},
		client.RawPatch(types.MergePatchType, raw))
}

func (r *GPUPoolCompactionReconciler) clearNodeMarker(ctx context.Context, m markerSpec, nodeName string) error {
	if r.Client == nil || nodeName == "" {
		return nil
	}
	raw, err := m.clearPatch()
	if err != nil {
		return err
	}
	err = r.Patch(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: nodeName}},
		client.RawPatch(types.MergePatchType, raw))
	if apierrors.IsNotFound(err) {
		return nil
	}
	return err
}

func (r *GPUPoolCompactionReconciler) markNodeDefragSource(ctx context.Context, poolName, nodeName string, reservedOnly bool) error {
	target := ""
	if reservedOnly {
		target = defragSourceTargetReserved
	}
	return r.markNode(ctx, sourceNodeMarker, nodeName, poolName, target)
}

func (r *GPUPoolCompactionReconciler) clearNodeDefragSourceMarker(ctx context.Context, nodeName string) error {
	return r.clearNodeMarker(ctx, sourceNodeMarker, nodeName)
}

func (r *GPUPoolCompactionReconciler) markNodeDefragEvictSkip(ctx context.Context, poolName, nodeName, reason string) error {
	return r.markNode(ctx, evictSkipMarker, nodeName, poolName, reason)
}

func (r *GPUPoolCompactionReconciler) clearNodeDefragEvictSkipMarker(ctx context.Context, nodeName string) error {
	return r.clearNodeMarker(ctx, evictSkipMarker, nodeName)
}

func defragEvictSkipNodeBelongsToPool(poolName string, node *corev1.Node) bool {
	return evictSkipMarker.belongsToPool(node, poolName)
}

// forEachPoolEvictSkipNode lists same-pool evict-skip nodes and invokes fn.
// When fn returns an error, iteration stops and the error is propagated.
func (r *GPUPoolCompactionReconciler) forEachPoolEvictSkipNode(
	ctx context.Context, pool *tfv1.GPUPool, fn func(node *corev1.Node) error,
) error {
	if pool == nil {
		return errors.New("pool is nil")
	}
	nodeList := &corev1.NodeList{}
	if err := r.List(ctx, nodeList, client.MatchingLabels{
		constants.DefragEvictSkipNodeLabel: constants.TrueStringValue,
	}); err != nil {
		return fmt.Errorf("list defrag evict-skip nodes: %w", err)
	}
	for i := range nodeList.Items {
		node := &nodeList.Items[i]
		if !defragEvictSkipNodeBelongsToPool(pool.Name, node) {
			continue
		}
		if err := fn(node); err != nil {
			return err
		}
	}
	return nil
}

// cleanupStaleDefragEvictSkipMarkers releases evict-skip markers whose nodes
// have already drained, letting the next step re-evaluate them. Per-node
// failures only log so a single stuck node never blocks the rest.
func (r *GPUPoolCompactionReconciler) cleanupStaleDefragEvictSkipMarkers(ctx context.Context, pool *tfv1.GPUPool) error {
	logger := log.FromContext(ctx)
	return r.forEachPoolEvictSkipNode(ctx, pool, func(node *corev1.Node) error {
		hasWorkers, err := r.hasActiveTensorFusionWorkerOnNode(ctx, node.Name)
		if err != nil {
			logger.Error(err, "skip evict-skip cleanup: list active TF workers failed",
				"node", node.Name, "pool", pool.Name)
			return nil
		}
		if hasWorkers {
			return nil
		}
		if err := r.clearNodeDefragEvictSkipMarker(ctx, node.Name); err != nil {
			logger.Error(err, "clear evict-skip marker failed",
				"node", node.Name, "pool", pool.Name)
		}
		return nil
	})
}

// clearAllDefragEvictSkipMarkersForPool drops every same-pool marker on
// campaign end, even when workers are still stuck, so the next cron tick
// gives each node a fresh chance. Best-effort per node.
func (r *GPUPoolCompactionReconciler) clearAllDefragEvictSkipMarkersForPool(ctx context.Context, pool *tfv1.GPUPool) error {
	logger := log.FromContext(ctx)
	return r.forEachPoolEvictSkipNode(ctx, pool, func(node *corev1.Node) error {
		if err := r.clearNodeDefragEvictSkipMarker(ctx, node.Name); err != nil {
			logger.Error(err, "clear evict-skip marker failed",
				"node", node.Name, "pool", pool.Name)
		}
		return nil
	})
}

// ----- progressive source-node continuation -----------------------------
//
// No continuation object is persisted: the source marker is the campaign
// state and everything else is re-derived from the cluster each reconcile.
// listAllTensorFusionWorkersOnNode returns every TF worker whose spec
// nodeName matches, including Terminating pods; the allocator store
// (listNodeWorkerPods) filters Terminating pods, so it cannot be used to
// decide whether a node is actually empty.
func (r *GPUPoolCompactionReconciler) listAllTensorFusionWorkersOnNode(ctx context.Context, nodeName string) ([]*corev1.Pod, error) {
	podList := &corev1.PodList{}
	if err := r.List(ctx, podList, client.MatchingFields{constants.NodeNameFieldRef: nodeName}); err != nil {
		return nil, fmt.Errorf("list pods on node %s: %w", nodeName, err)
	}
	out := make([]*corev1.Pod, 0, len(podList.Items))
	for i := range podList.Items {
		pod := &podList.Items[i]
		if !utils.IsTensorFusionWorker(pod) {
			continue
		}
		out = append(out, pod)
	}
	return out, nil
}

func nonTerminatingPods(pods []*corev1.Pod) []*corev1.Pod {
	out := make([]*corev1.Pod, 0, len(pods))
	for _, pod := range pods {
		if pod == nil || !pod.DeletionTimestamp.IsZero() {
			continue
		}
		out = append(out, pod)
	}
	return out
}

// selectDefragEvictionPod picks the deterministic next pod to evict. The
// full-cohort placement preflight already ran, so any pod in the candidate
// is movable; stable ordering just keeps behavior predictable.
func selectDefragEvictionPod(pods []*corev1.Pod) *corev1.Pod {
	sorted := make([]*corev1.Pod, 0, len(pods))
	for _, pod := range pods {
		if pod != nil {
			sorted = append(sorted, pod)
		}
	}
	if len(sorted) == 0 {
		return nil
	}
	sortDefragWorkerPods(sorted)
	return sorted[0]
}

// activeDefragSourceNodeForPool returns the same-pool node currently marked
// as a defrag source, if any.
func (r *GPUPoolCompactionReconciler) activeDefragSourceNodeForPool(ctx context.Context, pool *tfv1.GPUPool) (*corev1.Node, error) {
	nodeList := &corev1.NodeList{}
	if err := r.List(ctx, nodeList, client.MatchingLabels{
		constants.DefragSourceNodeLabel: constants.TrueStringValue,
	}); err != nil {
		return nil, fmt.Errorf("list defrag source nodes: %w", err)
	}
	for i := range nodeList.Items {
		node := &nodeList.Items[i]
		if defragSourceNodeBelongsToPool(pool.Name, node) {
			return node, nil
		}
	}
	return nil, nil
}

// continueActiveDefragSourceNode advances a source node that is still
// draining: wait while an eviction is in flight, otherwise re-run the
// complete-cohort preflight over the remaining workers and evict exactly one
// pod. It is called before the cron window so a campaign is not starved by a
// closed window; returning false means no progress was made, letting the
// normal guards (and the marker TTL sweep) take over.
func (r *GPUPoolCompactionReconciler) continueActiveDefragSourceNode(ctx context.Context, pool *tfv1.GPUPool) bool {
	if pool == nil || r.Client == nil || r.Allocator == nil || r.KubeClient == nil || r.Scheduler == nil {
		return false
	}
	if !r.Allocator.IsReady() {
		return false
	}
	node, err := r.activeDefragSourceNodeForPool(ctx, pool)
	if err != nil {
		log.FromContext(ctx).Error(err, "continue defrag: list source nodes failed", "pool", pool.Name)
		return false
	}
	if node == nil {
		return false
	}
	// One eviction in flight: the marked pod pauses the campaign until it
	// is gone.
	if blocked, err := r.hasActiveDefragEvictedPods(ctx, pool); err != nil || blocked {
		return true
	}
	workers, err := r.listAllTensorFusionWorkersOnNode(ctx, node.Name)
	if err != nil {
		log.FromContext(ctx).Error(err, "continue defrag: list workers failed", "node", node.Name)
		return false
	}
	live := nonTerminatingPods(workers)
	if len(live) == 0 {
		// Empty or only terminating workers: the safety sweep clears the
		// marker once the last pod object is actually gone.
		return false
	}
	if len(live) < len(workers) {
		// A worker is already Terminating but not marked yet (the in-flight
		// eviction whose label patch has not landed, or a crash window).
		// Never start a second eviction.
		return true
	}
	total, used := countPoolGPUUsage(r.Allocator.GetNodeGpuStore()[node.Name], pool.Name)
	if total == 0 {
		return false
	}
	sortDefragWorkerPods(live)
	logger := log.FromContext(ctx).WithValues("pool", pool.Name, "node", node.Name, "component", "defrag-resume")
	logger.Info("continue progressive defrag: planning next pod", "remaining", len(live))
	cand := &defragCandidate{
		nodeName:         node.Name,
		totalPoolGPUs:    total,
		usedPoolGPUs:     used,
		utilizationScore: gpuUtilizationPercent(used, total),
		workerPods:       live,
		reservedCapacity: r.defragCapacityTypeAware() && utils.IsReservedCapacityNode(node.Labels),
		// A drain keeps the rule it was planned with: a node picked above the
		// threshold goes on moving onto reserved capacity only, and an
		// ordinary drain stays ordinary even if the node's load has changed
		// since. A resumed drain never asks for a replacement node, its stats
		// are discarded.
		poolHasReservedNode: true,
		hourlyBilled:        r.defragCapacityTypeAware() && utils.IsHourlyBilledNode(node.Labels),
	}
	cand.aboveThreshold = cand.hourlyBilled && node.Annotations[defragSourceTargetAnnotation] == defragSourceTargetReserved
	return r.evictSingleDefragPod(ctx, pool, cand, r.Allocator.MaxWorkerPerNode(), &defragRunStats{}, logger) == defragCandidateEvicted
}

func (r *GPUPoolCompactionReconciler) markPodDefragEvicted(ctx context.Context, poolName string, pod *corev1.Pod) error {
	if r.KubeClient == nil {
		return errors.New("kube client is nil")
	}
	if pod == nil {
		return errors.New("pod is nil")
	}
	raw, err := evictedPodMarker.markPatch(poolName, "")
	if err != nil {
		return err
	}
	_, err = r.KubeClient.CoreV1().Pods(pod.Namespace).Patch(
		ctx, pod.Name, types.MergePatchType, raw, metav1.PatchOptions{},
	)
	if apierrors.IsNotFound(err) {
		return nil
	}
	return err
}

func (r *GPUPoolCompactionReconciler) clearPodDefragEvictedMarker(ctx context.Context, pod *corev1.Pod) error {
	if pod == nil {
		return nil
	}
	raw, err := evictedPodMarker.clearPatch()
	if err != nil {
		return err
	}
	target := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: pod.Namespace, Name: pod.Name}}
	if err := r.Patch(ctx, target, client.RawPatch(types.MergePatchType, raw)); err != nil {
		if apierrors.IsNotFound(err) {
			return nil
		}
		return err
	}
	return nil
}

func metadataMergePatch(labels, annotations map[string]any) ([]byte, error) {
	metadata := map[string]any{}
	if len(labels) > 0 {
		metadata["labels"] = labels
	}
	if len(annotations) > 0 {
		metadata["annotations"] = annotations
	}
	return json.Marshal(map[string]any{"metadata": metadata})
}

func (r *GPUPoolCompactionReconciler) patchPoolLastDefragTime(ctx context.Context, pool *tfv1.GPUPool, runStart time.Time) error {
	live := &tfv1.GPUPool{}
	if err := r.Get(ctx, client.ObjectKey{Name: pool.Name}, live); err != nil {
		return err
	}
	patch := client.MergeFrom(live.DeepCopy())
	now := metav1.NewTime(runStart)
	live.Status.LastDefragTime = &now
	return r.Status().Patch(ctx, live, patch)
}
