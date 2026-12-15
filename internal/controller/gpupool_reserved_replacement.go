// Replacing a node billed by the hour with a node on reserved capacity.
//
// Defrag moves workers onto nodes on reserved capacity that exist. When the
// pool has none with room, the capacity reservation itself may still have: it
// is paid for whether an instance runs in it or not. In that case defrag asks
// the node expander for one node on reserved capacity only, and moves the
// workers in its later steps, once the node has registered its GPUs. The node
// billed by the hour is then empty and compaction reclaims it.
package controller

import (
	"context"
	"fmt"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/scheduler/expander"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	defragEventReservedReplacement = "DefragReservedReplacement"
)

// reservedReplacementMinWindow is how much of the defrag campaign window must
// be left for a replacement node to be requested. A node takes minutes to
// launch and register its GPUs; one that comes up after the window has closed
// would sit empty until it is reclaimed. A variable so tests can change it.
var reservedReplacementMinWindow = 20 * time.Minute

// reservedReplacementFunc is expander.NodeExpander.RequestReservedReplacement.
type reservedReplacementFunc func(
	ctx context.Context, req expander.ReservedReplacementRequest,
) (expander.ReservedReplacementResult, error)

// noteReplacementCandidate remembers the first node of a defrag step that is
// billed by the hour (on-demand or spot by its capacity type label; a node
// without the label may be an on-premises machine) and whose workers found no
// target. The candidates are
// sorted, so that is the one with the fewest GPUs in use.
func (r *GPUPoolCompactionReconciler) noteReplacementCandidate(cand *defragCandidate, stats *defragRunStats) {
	if stats == nil || stats.replacementCandidate != nil || cand == nil {
		return
	}
	if !r.defragCapacityTypeAware() || !cand.hourlyBilled {
		return
	}
	stats.replacementCandidate = cand
}

func (r *GPUPoolCompactionReconciler) reservedReplacementRequester() reservedReplacementFunc {
	if r.requestReservedReplacement != nil {
		return r.requestReservedReplacement
	}
	if r.Expander != nil {
		return r.Expander.RequestReservedReplacement
	}
	return nil
}

// maybeRequestReservedReplacement asks for one node on reserved capacity to
// take over the workers of cand, a node billed by the hour that defrag could
// not drain. It is called when a defrag step moved nothing.
//
// It must not let the pool grow. The request is for reserved capacity only, so
// it cannot become one more node billed by the hour, and the expander keeps
// one request per pool pending and backs off when a node it got was not used.
// On top of that nothing is requested while the pool has an idle node: either
// that node is the target defrag should use, or it is a node that has been
// emptied and not reclaimed yet, and until it is gone a replacement would only
// add to it.
func (r *GPUPoolCompactionReconciler) maybeRequestReservedReplacement(
	ctx context.Context, pool *tfv1.GPUPool, cand *defragCandidate, stats *defragRunStats,
) {
	request := r.reservedReplacementRequester()
	if request == nil || cand == nil || len(cand.workerPods) == 0 || !r.defragCapacityTypeAware() {
		return
	}
	l := log.FromContext(ctx).WithValues("pool", pool.Name, "component", "defrag", "node", cand.nodeName)

	if deadline, ok := ctx.Deadline(); ok && time.Until(deadline) < reservedReplacementMinWindow {
		l.V(4).Info("no replacement on reserved capacity: the defrag window closes too soon")
		return
	}
	pendingGPUNodeStateLock.RLock()
	provisioning := len(PendingGPUNodeClaim[pool.Name]) > 0 || len(PendingDeletionGPUNodes[pool.Name]) > 0
	pendingGPUNodeStateLock.RUnlock()
	if provisioning {
		return
	}
	idleNode, err := r.idleNodeInPool(ctx, pool)
	if err != nil {
		l.Error(err, "no replacement on reserved capacity: cannot tell whether the pool has an idle node")
		return
	}
	if idleNode != "" {
		l.V(4).Info("no replacement on reserved capacity: the pool has an idle node", "idleNode", idleNode)
		return
	}
	// A node whose workers cannot be evicted now would leave the new node empty.
	if blocked, reason, err := r.checkDefragPDBPreflight(ctx, cand); err != nil || blocked {
		l.V(4).Info("no replacement on reserved capacity: workers cannot be evicted now", "reason", reason, "err", err)
		return
	}

	pods := make([]*corev1.Pod, 0, len(cand.workerPods))
	for _, pod := range cand.workerPods {
		pods = append(pods, cloneAsUnscheduledWorker(pod))
	}
	result, err := request(ctx, expander.ReservedReplacementRequest{
		Pool:       pool.Name,
		SourceNode: cand.nodeName,
		Pods:       pods,
	})
	if err != nil {
		l.Error(err, "request for a replacement node on reserved capacity failed")
		return
	}
	if result.NodeClaim == "" {
		l.V(4).Info("no replacement on reserved capacity", "reason", result.Reason)
		return
	}
	if stats != nil {
		stats.ReservedReplacements++
	}
	l.Info("requested a node on reserved capacity to replace a node billed by the hour", "nodeClaim", result.NodeClaim)
	r.Recorder.Eventf(pool, nil, corev1.EventTypeNormal, defragEventReservedReplacement, defragEventReservedReplacement,
		"requested node %s on reserved capacity to take over the %d TF workers of node %s",
		result.NodeClaim, len(cand.workerPods), cand.nodeName)
}

// idleNodeInPool returns the name of a node of the pool that hosts no TF
// worker and no pod using a GPU natively, "" if there is none. Nodes that are
// still starting count: their GPUs are about to become room.
func (r *GPUPoolCompactionReconciler) idleNodeInPool(ctx context.Context, pool *tfv1.GPUPool) (string, error) {
	gpuNodes := &tfv1.GPUNodeList{}
	if err := r.List(ctx, gpuNodes, client.MatchingLabels(map[string]string{
		fmt.Sprintf(constants.GPUNodePoolIdentifierLabelFormat, pool.Name): constants.TrueStringValue,
	})); err != nil {
		return "", err
	}
	workers := r.Allocator.GetNodeWorkerStoreSnapshot()
	for i := range gpuNodes.Items {
		gpuNode := &gpuNodes.Items[i]
		if !gpuNode.DeletionTimestamp.IsZero() || len(workers[gpuNode.Name]) > 0 {
			continue
		}
		hasNative, _, err := r.nodeHasNativeGPUPod(ctx, gpuNode.Name)
		if err != nil {
			return "", err
		}
		if !hasNative {
			return gpuNode.Name, nil
		}
	}
	return "", nil
}

// nodeAwaitsExpansionWorkload reports whether the node was requested by the
// node expander and is still shielded for the pod or the workers it was
// requested for. Such a node is empty on purpose; compaction leaves it alone
// until the shield is lifted.
func (r *GPUPoolCompactionReconciler) nodeAwaitsExpansionWorkload(ctx context.Context, nodeName string) bool {
	node := &corev1.Node{}
	if err := r.Get(ctx, client.ObjectKey{Name: nodeName}, node); err != nil {
		return false
	}
	return expander.IsExpansionProtected(node.Annotations, time.Now())
}
