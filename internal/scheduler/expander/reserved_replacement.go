package expander

import (
	"context"
	"fmt"
	"sort"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/metrics"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	"sigs.k8s.io/controller-runtime/pkg/client"
	karpv1 "sigs.k8s.io/karpenter/pkg/apis/v1"
)

// Replacing a node billed by the hour with one on reserved capacity.
//
// Defrag moves workers onto reserved capacity that already runs as a node. A
// capacity reservation nobody launched into is invisible to it: the workers
// stay on on-demand nodes while the reservation is paid for and idle. For that
// case defrag asks the expander for one more node, on reserved capacity only,
// and moves the workers once it has registered.
//
// The request is a Karpenter NodeClaim narrowed to
// karpenter.sh/capacity-type In [reserved]. Karpenter launches such a claim
// into a capacity reservation or not at all: with no reserved offering left
// the claim fails with InsufficientCapacity and is deleted, it never turns into
// an on-demand node. A failed request therefore costs nothing, and a node that
// was launched but ends up unused costs nothing either, as the reservation is
// billed whether an instance runs in it or not.
//
// What bounds the number of nodes: one request per GPUPool is pending at a
// time, a request that did not end with workers on the new node backs the pool
// off for hours, and the caller only asks while the pool has no idle node.

// constants.Domain is a variable, so these are too; they are never assigned.
var (
	// ReservedReplacementLabel marks a NodeClaim, and through Karpenter its
	// Node, that was requested to take over the workers of a node billed by
	// the hour. The value is the GPUPool the request was made for.
	ReservedReplacementLabel = constants.Domain + "/reserved-replacement"
)

// reservedReplacementProtectionOwner is the value of
// expansionProtectedForAnnotation on a replacement node: it was not requested
// for one pending pod, so only the deadline ends its protection.
const reservedReplacementProtectionOwner = "reserved-replacement"

// Variables so tests can shorten them.
var (
	// reservedReplacementPendingTTL is how long a replacement node may take to
	// receive its first worker. Until then no other replacement is requested
	// for the pool and the node is shielded from Karpenter's consolidation and
	// from compaction; after it the node is treated like any other idle node.
	reservedReplacementPendingTTL = 30 * time.Minute
	// reservedReplacementBackoff is how long a pool waits after a replacement
	// that did not end with workers on the new node. It doubles with every
	// failure in a row, up to reservedReplacementMaxBackoff.
	reservedReplacementBackoff    = 30 * time.Minute
	reservedReplacementMaxBackoff = 6 * time.Hour
)

// ReservedReplacementRequest asks for one node on reserved capacity that can
// take over the workers of SourceNode.
type ReservedReplacementRequest struct {
	// Pool is the GPUPool of the source node.
	Pool string
	// SourceNode is the node whose workers are to be moved.
	SourceNode string
	// Pods are the TF workers of the source node, copied and with their node
	// assignment cleared. The expander may modify them.
	Pods []*corev1.Pod
}

// ReservedReplacementResult tells what became of a request.
type ReservedReplacementResult struct {
	// NodeClaim is the name of the NodeClaim that was created, "" if none was.
	NodeClaim string
	// Reason says why no NodeClaim was created.
	Reason string
}

// reservedReplacementState is what the expander remembers per GPUPool about
// the last replacement it requested.
type reservedReplacementState struct {
	// claim is the last NodeClaim requested, settled once its outcome is known.
	claim   string
	settled bool
	// failures counts the replacements in a row that did not end with workers
	// on the new node, failedAt is when the last one was found out.
	failures int
	failedAt time.Time
}

// RequestReservedReplacement creates a NodeClaim for a node on reserved
// capacity that fits the workers of the source node, unless a replacement for
// the pool is still pending, the pool is backing off, or no Karpenter NodePool
// that offers reserved capacity can host the workers.
func (e *NodeExpander) RequestReservedReplacement(
	ctx context.Context, req ReservedReplacementRequest,
) (ReservedReplacementResult, error) {
	if e == nil || len(req.Pods) == 0 || req.Pool == "" {
		return ReservedReplacementResult{Reason: "nothing to replace"}, nil
	}
	if e.allocator != nil && !e.allocator.PreferReservedCapacity() {
		return ReservedReplacementResult{Reason: "preferReservedCapacity is off"}, nil
	}
	e.mu.RLock()
	inFlight := len(e.inFlightNodes)
	e.mu.RUnlock()
	if inFlight > 0 {
		// Pending pods are waiting for nodes. Their nodes come first, and the
		// picture of the pool changes once they are up.
		return ReservedReplacementResult{Reason: "a node expansion is in flight"}, nil
	}

	now := time.Now()
	pending, err := e.settleReservedReplacements(ctx, req.Pool, now)
	if err != nil {
		return ReservedReplacementResult{}, err
	}
	if pending != "" {
		return ReservedReplacementResult{Reason: fmt.Sprintf("replacement NodeClaim %s is still pending", pending)}, nil
	}
	if until, backingOff := e.reservedReplacementBackoffUntil(req.Pool, now); backingOff {
		return ReservedReplacementResult{
			Reason: fmt.Sprintf("backing off until %s after a replacement that was not used", until.UTC().Format(time.RFC3339)),
		}, nil
	}

	// Cheap checks before any scheduling simulation: most clusters have no
	// NodePool with reserved capacity at all.
	reservedNodePools, err := e.nodePoolsWithReservedNodes(ctx)
	if err != nil {
		return ReservedReplacementResult{}, err
	}
	offering, err := e.nodePoolsOfferingReservedCapacity(ctx, reservedNodePools)
	if err != nil {
		return ReservedReplacementResult{}, err
	}
	if len(offering) == 0 {
		return ReservedReplacementResult{Reason: "no Karpenter NodePool offers reserved capacity"}, nil
	}

	templates, err := e.reservedReplacementTemplates(ctx, req.Pods)
	if err != nil {
		return ReservedReplacementResult{}, err
	}
	nodeGPUs := e.allocator.GetNodeGpuStore()
	for _, template := range templates {
		nodePoolName := template.Labels[karpv1.NodePoolLabelKey]
		if _, ok := offering[nodePoolName]; !ok {
			continue
		}
		sourceClaim, ok := e.karpenterNodeClaimOf(ctx, template)
		if !ok {
			continue
		}
		preparedNode, preparedGPUs := e.prepareNewNodesForScheduleAttempt(template, nodeGPUs[template.Name])
		if !e.workersFitNewNode(req.Pods, preparedGPUs) {
			continue
		}
		if err := e.createKarpenterNodeClaim(ctx, req.Pods[0], preparedNode, sourceClaim, &req); err != nil {
			return ReservedReplacementResult{}, err
		}
		e.mu.Lock()
		state := e.reservedReplacementStateOf(req.Pool)
		state.claim, state.settled = preparedNode.Name, false
		e.mu.Unlock()
		e.logger.Info("requested a node on reserved capacity to replace a node billed by the hour",
			"pool", req.Pool, "sourceNode", req.SourceNode, "nodeClaim", preparedNode.Name,
			"nodePool", nodePoolName, "templateNode", template.Name, "workers", len(req.Pods))
		return ReservedReplacementResult{NodeClaim: preparedNode.Name}, nil
	}
	return ReservedReplacementResult{Reason: "no node of a NodePool with reserved capacity can serve as a template for the workers"}, nil
}

// reservedReplacementStateOf returns the state of a pool, creating it. The
// caller holds e.mu.
func (e *NodeExpander) reservedReplacementStateOf(pool string) *reservedReplacementState {
	if e.reservedReplacements == nil {
		e.reservedReplacements = make(map[string]*reservedReplacementState)
	}
	state := e.reservedReplacements[pool]
	if state == nil {
		state = &reservedReplacementState{}
		e.reservedReplacements[pool] = state
	}
	return state
}

// settleReservedReplacements looks at the replacement NodeClaims of a pool and
// returns the name of one that is still pending, "" if none is. It also
// settles the outcome of the last request: workers on the new node make it a
// success, a NodeClaim that is gone or outlived the pending TTL without
// workers a failure.
//
// Whether a NodeClaim is pending is read from the cluster, not from memory, so
// an operator that restarts does not request a second node next to one that is
// still starting.
func (e *NodeExpander) settleReservedReplacements(ctx context.Context, pool string, now time.Time) (string, error) {
	nodeClaims := &karpv1.NodeClaimList{}
	if err := e.client.List(ctx, nodeClaims, client.MatchingLabels{ReservedReplacementLabel: pool}); err != nil {
		if meta.IsNoMatchError(err) {
			return "", nil
		}
		return "", fmt.Errorf("list replacement NodeClaims of pool %s: %w", pool, err)
	}
	workers := e.allocator.GetNodeWorkerStoreSnapshot()

	pending := ""
	used := make(map[string]struct{}, len(nodeClaims.Items))
	for i := range nodeClaims.Items {
		nodeClaim := &nodeClaims.Items[i]
		if nodeName := nodeClaim.Status.NodeName; nodeName != "" && len(workers[nodeName]) > 0 {
			used[nodeClaim.Name] = struct{}{}
			continue
		}
		if !nodeClaim.DeletionTimestamp.IsZero() {
			continue
		}
		if now.Sub(nodeClaim.CreationTimestamp.Time) < reservedReplacementPendingTTL {
			pending = nodeClaim.Name
		}
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	state := e.reservedReplacementStateOf(pool)
	if state.claim == "" || state.settled {
		return pending, nil
	}
	if _, ok := used[state.claim]; ok {
		state.settled, state.failures = true, 0
		return pending, nil
	}
	if pending == state.claim {
		return pending, nil
	}
	state.settled = true
	state.failures++
	state.failedAt = now
	e.logger.Info("replacement node on reserved capacity was not used, backing off",
		"pool", pool, "nodeClaim", state.claim, "failuresInARow", state.failures)
	return pending, nil
}

func (e *NodeExpander) reservedReplacementBackoffUntil(pool string, now time.Time) (time.Time, bool) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	state := e.reservedReplacements[pool]
	if state == nil || state.failures == 0 {
		return time.Time{}, false
	}
	backoff := reservedReplacementBackoff
	for i := 1; i < state.failures && backoff < reservedReplacementMaxBackoff; i++ {
		backoff *= 2
	}
	if backoff > reservedReplacementMaxBackoff {
		backoff = reservedReplacementMaxBackoff
	}
	until := state.failedAt.Add(backoff)
	return until, now.Before(until)
}

// nodePoolsWithReservedNodes returns the Karpenter NodePools that have a node
// on reserved capacity right now.
func (e *NodeExpander) nodePoolsWithReservedNodes(ctx context.Context) (map[string]struct{}, error) {
	nodes := &corev1.NodeList{}
	if err := e.client.List(ctx, nodes, client.MatchingLabels{
		karpv1.CapacityTypeLabelKey: karpv1.CapacityTypeReserved,
	}); err != nil {
		return nil, fmt.Errorf("list nodes on reserved capacity: %w", err)
	}
	nodePools := make(map[string]struct{}, len(nodes.Items))
	for i := range nodes.Items {
		if nodePool := nodes.Items[i].Labels[karpv1.NodePoolLabelKey]; nodePool != "" {
			nodePools[nodePool] = struct{}{}
		}
	}
	return nodePools, nil
}

// nodePoolsOfferingReservedCapacity returns the Karpenter NodePools a
// reserved-only NodeClaim may be created for.
func (e *NodeExpander) nodePoolsOfferingReservedCapacity(
	ctx context.Context, withReservedNodes map[string]struct{},
) (map[string]struct{}, error) {
	nodePools := &karpv1.NodePoolList{}
	if err := e.client.List(ctx, nodePools); err != nil {
		if meta.IsNoMatchError(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("list Karpenter NodePools: %w", err)
	}
	offering := make(map[string]struct{}, len(nodePools.Items))
	for i := range nodePools.Items {
		nodePool := &nodePools.Items[i]
		if !nodePool.DeletionTimestamp.IsZero() {
			continue
		}
		_, hasReservedNode := withReservedNodes[nodePool.Name]
		if nodePoolOffersReservedCapacity(nodePool.Spec.Template.Spec.Requirements, hasReservedNode) {
			offering[nodePool.Name] = struct{}{}
		}
	}
	return offering, nil
}

// nodePoolOffersReservedCapacity reports whether a NodePool with these
// requirements is worth asking for a node on reserved capacity.
//
// A NodePool that rules the capacity type out is never asked: Karpenter
// replaces a node whose capacity type its NodePool does not allow. One that
// names reserved is asked. One that says nothing about the capacity type can
// launch into a reservation too, but only if its node class selects one, which
// cannot be told from here; it is asked only when it has proven it by running
// a node on reserved capacity (hasReservedNode). Without that, every cluster
// that has no reservation at all would see a failing NodeClaim per defrag
// window.
func nodePoolOffersReservedCapacity(requirements []karpv1.NodeSelectorRequirementWithMinValues, hasReservedNode bool) bool {
	named := false
	for _, requirement := range requirements {
		if requirement.Key != karpv1.CapacityTypeLabelKey {
			continue
		}
		listed := false
		for _, value := range requirement.Values {
			if value == karpv1.CapacityTypeReserved {
				listed = true
			}
		}
		switch requirement.Operator {
		case corev1.NodeSelectorOpIn:
			if !listed {
				return false
			}
			named = true
		case corev1.NodeSelectorOpNotIn:
			if listed {
				return false
			}
		case corev1.NodeSelectorOpExists:
		default:
			// DoesNotExist, Gt, Lt: no capacity type satisfies them.
			return false
		}
	}
	return named || hasReservedNode
}

// reservedReplacementTemplates returns the nodes that pass every scheduler
// filter but the GPU ones for all the workers, in the order they are tried as
// the template of the replacement node: nodes on reserved capacity first, as
// their shape is what a reservation is known to deliver.
func (e *NodeExpander) reservedReplacementTemplates(ctx context.Context, pods []*corev1.Pod) ([]*corev1.Node, error) {
	var templates map[string]*corev1.Node
	for _, pod := range pods {
		nodes, err := e.simulateSchedulingWithoutGPU(ctx, pod)
		if err != nil {
			return nil, fmt.Errorf("simulate scheduling of %s/%s: %w", pod.Namespace, pod.Name, err)
		}
		fitting := make(map[string]*corev1.Node, len(nodes))
		for _, node := range nodes {
			if node == nil {
				continue
			}
			if templates != nil {
				if _, ok := templates[node.Name]; !ok {
					continue
				}
			}
			fitting[node.Name] = node
		}
		templates = fitting
		if len(templates) == 0 {
			return nil, nil
		}
	}
	ordered := make([]*corev1.Node, 0, len(templates))
	for _, node := range templates {
		ordered = append(ordered, node)
	}
	sort.Slice(ordered, func(i, j int) bool {
		ri, rj := utils.IsReservedCapacityNode(ordered[i].Labels), utils.IsReservedCapacityNode(ordered[j].Labels)
		if ri != rj {
			return ri
		}
		return ordered[i].Name < ordered[j].Name
	})
	return ordered, nil
}

// karpenterNodeClaimOf returns the Karpenter NodeClaim of a node, if the node
// belongs to a Karpenter NodePool directly. A node whose NodeClaim is
// controlled by a GPUNodeClaim is provisioned by TensorFusion's own cloud
// provider path, which does not request reserved capacity.
func (e *NodeExpander) karpenterNodeClaimOf(ctx context.Context, node *corev1.Node) (*karpv1.NodeClaim, bool) {
	for _, owner := range node.OwnerReferences {
		if owner.Kind != constants.KarpenterNodeClaimKind {
			continue
		}
		nodeClaim := &karpv1.NodeClaim{}
		if err := e.client.Get(ctx, client.ObjectKey{Name: owner.Name}, nodeClaim); err != nil {
			return nil, false
		}
		hasNodePoolParent := false
		for _, claimOwner := range nodeClaim.OwnerReferences {
			if claimOwner.Controller != nil && *claimOwner.Controller && claimOwner.Kind == tfv1.GPUNodeClaimKind {
				return nil, false
			}
			if claimOwner.Kind == constants.KarpenterNodePoolKind {
				hasNodePoolParent = true
			}
		}
		return nodeClaim, hasNodePoolParent
	}
	return nil, false
}

// workersFitNewNode reports whether all the workers fit together on the GPUs
// of a node that does not exist yet. It is an estimate from the template
// node's GPUs; the node Karpenter launches may be of another instance type.
// Defrag simulates the placement again on the real node before it evicts
// anything.
func (e *NodeExpander) workersFitNewNode(pods []*corev1.Pod, gpus []*tfv1.GPU) bool {
	if len(gpus) == 0 {
		return false
	}
	free := make(map[string]*tfv1.GPU, len(gpus))
	for _, gpu := range gpus {
		if gpu != nil {
			free[gpu.Name] = gpu.DeepCopy()
		}
	}
	for _, pod := range pods {
		allocRequest, _, err := utils.ComposeAllocationRequest(e.ctx, pod)
		if err != nil {
			return false
		}
		remaining := make([]*tfv1.GPU, 0, len(free))
		for _, gpu := range free {
			remaining = append(remaining, gpu)
		}
		filtered, _, err := e.allocator.Filter(allocRequest, remaining, false)
		if err != nil || len(filtered) == 0 {
			return false
		}
		if !applyPreScheduledAllocationToInflightGPUs(e.allocator, allocRequest, free) {
			return false
		}
	}
	return true
}

// createReservedReplacementNodeClaim finishes and creates the NodeClaim of a
// replacement node: narrowed to reserved capacity, marked and shielded.
func (e *NodeExpander) createReservedReplacementNodeClaim(
	ctx context.Context, nodeClaim *karpv1.NodeClaim, replacement *ReservedReplacementRequest,
) error {
	// Reserved capacity or nothing: Karpenter launches a claim narrowed like
	// this into a capacity reservation and fails it when none has room. It
	// must never become one more node billed by the hour.
	if !mergeKarpenterRequirements(&nodeClaim.Spec, map[string][]string{
		karpv1.CapacityTypeLabelKey: {karpv1.CapacityTypeReserved},
	}) {
		return fmt.Errorf("karpenter node pool %s does not allow reserved capacity", nodeClaim.Labels[karpv1.NodePoolLabelKey])
	}
	nodeClaim.Labels[ReservedReplacementLabel] = replacement.Pool
	protectReservedReplacementNodeClaim(nodeClaim, time.Now())
	if err := e.client.Create(ctx, nodeClaim); err != nil {
		return fmt.Errorf("failed to create NodeClaim: %w", err)
	}
	// Not tracked as in flight: pending pods must not be parked on a node that
	// only exists if a reservation has room, and no pod waits for it.
	metrics.SetAutoscalingMetrics(replacement.Pool, true)
	return nil
}

// expansionEventf records an event on the pod a node is requested for. The
// workers of a replacement are running and not waiting for a node: they get
// none.
func (e *NodeExpander) expansionEventf(
	pod *corev1.Pod, replacement *ReservedReplacementRequest, eventType, reason, action, note string, args ...any,
) {
	if replacement == nil {
		e.eventRecorder.Eventf(pod, nil, eventType, reason, action, note, args...)
	}
}

// nodeClaimRequests is what the NodeClaim of a new node asks for: the requests
// of the pending pod, or of all the workers a replacement node is to take, so
// that the instance type Karpenter picks can hold them together.
func nodeClaimRequests(pod *corev1.Pod, replacement *ReservedReplacementRequest) corev1.ResourceList {
	if replacement == nil {
		return nodeClaimRequestsForPod(pod)
	}
	total := corev1.ResourceList{}
	for _, pod := range replacement.Pods {
		for name, quantity := range nodeClaimRequestsForPod(pod) {
			sum := total[name]
			sum.Add(quantity)
			total[name] = sum
		}
	}
	return total
}

// protectReservedReplacementNodeClaim shields a replacement NodeClaim from
// Karpenter's consolidation until its pending TTL has passed. Until defrag has
// moved the first worker the node is empty, and Karpenter would remove it once
// the NodePool's consolidateAfter is over.
func protectReservedReplacementNodeClaim(nodeClaim *karpv1.NodeClaim, now time.Time) {
	if nodeClaim.Annotations == nil {
		nodeClaim.Annotations = make(map[string]string, 3)
	}
	nodeClaim.Annotations[karpv1.DoNotDisruptAnnotationKey] = constants.TrueStringValue
	nodeClaim.Annotations[expansionProtectedUntilAnnotation] = now.Add(reservedReplacementPendingTTL).UTC().Format(time.RFC3339)
	nodeClaim.Annotations[expansionProtectedForAnnotation] = reservedReplacementProtectionOwner
}

// IsExpansionProtected reports whether the annotations of a Node or NodeClaim
// say that the expander requested it and still shields it: the pod or the
// workers it was requested for have not arrived and its deadline has not
// passed. Such a node is empty on purpose and must not be reclaimed.
func IsExpansionProtected(annotations map[string]string, now time.Time) bool {
	raw, ok := annotations[expansionProtectedUntilAnnotation]
	if !ok {
		return false
	}
	until, err := time.Parse(time.RFC3339, raw)
	return err == nil && now.Before(until)
}

// SetReservedReplacementTimingForTesting shortens the pending TTL and the
// backoff of replacement requests and returns a function that restores them.
func SetReservedReplacementTimingForTesting(pendingTTL, backoff time.Duration) func() {
	oldTTL, oldBackoff := reservedReplacementPendingTTL, reservedReplacementBackoff
	reservedReplacementPendingTTL, reservedReplacementBackoff = pendingTTL, backoff
	return func() { reservedReplacementPendingTTL, reservedReplacementBackoff = oldTTL, oldBackoff }
}
