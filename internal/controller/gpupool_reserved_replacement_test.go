package controller

import (
	"context"
	"fmt"
	"testing"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/scheduler/expander"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	clientgofake "k8s.io/client-go/kubernetes/fake"
	ctrlclient "sigs.k8s.io/controller-runtime/pkg/client"
)

// replacementTestNode is a 4-GPU node of pool-a with usedGPUs workers, one
// whole GPU each.
type replacementTestNode struct {
	name         string
	capacityType string
	usedGPUs     int
}

func replacementTestObjects(nodes ...replacementTestNode) []ctrlclient.Object {
	created := time.Now().Add(-3 * time.Hour)
	var objects []ctrlclient.Object
	for _, n := range nodes {
		gpuNode := newDefragGPUNode(n.name)
		if n.capacityType != "" {
			gpuNode.Labels[testCapacityTypeLabel] = n.capacityType
		}
		gpuNode.CreationTimestamp = metav1.NewTime(created)
		objects = append(objects,
			&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: n.name, Labels: capacityTypeLabels(n.capacityType)}},
			gpuNode)
		for i := 0; i < 4; i++ {
			objects = append(objects, gpuWithUsageOnNode(fmt.Sprintf("%s-gpu-%d", n.name, i), n.name, "100", "10Gi"))
		}
		for i := 0; i < n.usedGPUs; i++ {
			pod := newDefragWorkerPod(fmt.Sprintf("worker-%s-%d", n.name, i), n.name, created)
			pod.Annotations[constants.GPUDeviceIDsAnnotation] = fmt.Sprintf("%s-gpu-%d", n.name, i)
			objects = append(objects, pod)
		}
	}
	return objects
}

type replacementRecorder struct {
	requests []expander.ReservedReplacementRequest
	result   expander.ReservedReplacementResult
}

func (rr *replacementRecorder) request(
	_ context.Context, req expander.ReservedReplacementRequest,
) (expander.ReservedReplacementResult, error) {
	rr.requests = append(rr.requests, req)
	return rr.result, nil
}

// newReplacementTestReconciler builds a reconciler over the nodes whose
// replacement requests are recorded and whose placement simulation answers
// canRelocate.
func newReplacementTestReconciler(
	t *testing.T, canRelocate bool, nodes ...replacementTestNode,
) (*GPUPoolCompactionReconciler, *tfv1.GPUPool, *replacementRecorder, *int) {
	t.Helper()
	pool := newDefragTestPool()
	objects := append([]ctrlclient.Object{pool}, replacementTestObjects(nodes...)...)
	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	primeAllocatorWorkerStore(t, r)
	r.Allocator.SetPreferReservedCapacity(true)

	recorder := &replacementRecorder{result: expander.ReservedReplacementResult{NodeClaim: "tensor-fusion-new"}}
	r.requestReservedReplacement = recorder.request
	simulations := 0
	r.defragSimulate = func(context.Context, *tfv1.GPUPool, *defragCandidate, int) (bool, *defragPlacementDiagnostics, error) {
		simulations++
		return canRelocate, nil, nil
	}
	return r, pool, recorder, &simulations
}

func TestCollectDefragCandidates_KeepsHourlyBilledNodesAboveTheThreshold(t *testing.T) {
	nodes := []replacementTestNode{
		{name: "on-demand-busy", capacityType: "on-demand", usedGPUs: 3}, // 75% > 40%
		{name: "reserved-busy", capacityType: "reserved", usedGPUs: 3},
		{name: "unlabelled-busy", usedGPUs: 3},
		{name: "on-demand-quiet", capacityType: "on-demand", usedGPUs: 1},
	}
	collect := func(preferReserved bool) map[string]*defragCandidate {
		r, pool, _, _ := newReplacementTestReconciler(t, false, nodes...)
		r.Allocator.SetPreferReservedCapacity(preferReserved)
		candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
		if err != nil {
			t.Fatalf("collect: %v", err)
		}
		byName := make(map[string]*defragCandidate, len(candidates))
		for _, cand := range candidates {
			byName[cand.nodeName] = cand
		}
		return byName
	}

	candidates := collect(true)
	if cand := candidates["on-demand-busy"]; cand == nil || !cand.aboveThreshold || !cand.hourlyBilled || !cand.poolHasReservedNode {
		t.Fatalf("the busy on-demand node must be a candidate above the threshold that knows of the reserved node, got %+v", cand)
	}
	if candidates["unlabelled-busy"] != nil {
		t.Fatalf("a node without a capacity type label is not known to be billed by the hour: the threshold applies")
	}
	if candidates["reserved-busy"] != nil {
		t.Fatalf("a well-used reserved node must stay out: draining it saves nothing")
	}
	if cand := candidates["on-demand-quiet"]; cand == nil || cand.aboveThreshold {
		t.Fatalf("a node below the threshold is an ordinary candidate, got %+v", cand)
	}

	// With the preference off the threshold applies to every node as before.
	candidates = collect(false)
	if len(candidates) != 1 || candidates["on-demand-quiet"] == nil {
		t.Fatalf("with the preference off only the node below the threshold is a candidate, got %v", candidates)
	}
}

func TestDefragTargetDirectionGate_AboveThresholdOnlyOntoReservedCapacity(t *testing.T) {
	source := defragSource{utilization: 75, aboveThreshold: true}
	category, _, ok := defragTargetDirectionGate(source, &nodeBudget{usedGPUs: 4, totalGPUs: 4})
	if ok || category != "utilization-threshold" {
		t.Fatalf("a busier node billed by the hour must not take the workers, got ok=%v category=%q", ok, category)
	}
	if _, _, ok := defragTargetDirectionGate(source, &nodeBudget{usedGPUs: 0, totalGPUs: 4, reservedCapacity: true}); !ok {
		t.Fatalf("reserved capacity must take the workers of a node above the threshold")
	}
}

// The case this exists for: workers run on an on-demand node, the pool has no
// node on reserved capacity at all, the reservation is idle.
func TestRunDefragStep_RequestsAReservedNodeForAnHourlyBilledNode(t *testing.T) {
	r, pool, recorder, simulations := newReplacementTestReconciler(t, false,
		replacementTestNode{name: "on-demand-busy", capacityType: "on-demand", usedGPUs: 3})

	result := r.runDefragStep(context.Background(), pool, time.Now())
	if result.evictedNode {
		t.Fatalf("nothing may be evicted before the replacement node exists")
	}
	if *simulations != 0 {
		t.Fatalf("without a reserved node there is nothing to simulate, got %d simulations", *simulations)
	}
	if len(recorder.requests) != 1 {
		t.Fatalf("got %d replacement requests, want 1", len(recorder.requests))
	}
	req := recorder.requests[0]
	if req.Pool != pool.Name || req.SourceNode != "on-demand-busy" || len(req.Pods) != 3 {
		t.Fatalf("unexpected request: pool=%s source=%s pods=%d", req.Pool, req.SourceNode, len(req.Pods))
	}
	for _, pod := range req.Pods {
		if pod.Spec.NodeName != "" || pod.Annotations[constants.GPUDeviceIDsAnnotation] != "" {
			t.Fatalf("the workers must be handed over as unscheduled copies, got %s on %q", pod.Name, pod.Spec.NodeName)
		}
	}
	if stats := GetDefragLastRunStats()[pool.Name]; stats.ReservedReplacements != 1 {
		t.Fatalf("stats.ReservedReplacements = %d, want 1", stats.ReservedReplacements)
	}
}

func TestRunDefragStep_NoReplacementRequest(t *testing.T) {
	busyOnDemand := replacementTestNode{name: "on-demand-busy", capacityType: "on-demand", usedGPUs: 3}
	cases := []struct {
		name        string
		nodes       []replacementTestNode
		canRelocate bool
		prepare     func(t *testing.T, r *GPUPoolCompactionReconciler)
		ctx         func() (context.Context, context.CancelFunc)
	}{
		{
			name:  "the pool has an idle node billed by the hour that is not reclaimed yet",
			nodes: []replacementTestNode{busyOnDemand, {name: "on-demand-idle", capacityType: "on-demand"}},
		},
		{
			name:  "the pool has an idle reserved node, defrag is to use that one",
			nodes: []replacementTestNode{busyOnDemand, {name: "reserved-idle", capacityType: "reserved"}},
		},
		{
			name:  "the node has no capacity type label, it may be an on-premises machine",
			nodes: []replacementTestNode{{name: "unlabelled-quiet", usedGPUs: 1}},
		},
		{
			name:  "the node runs on reserved capacity itself",
			nodes: []replacementTestNode{{name: "reserved-quiet", capacityType: "reserved", usedGPUs: 1}},
		},
		{
			name:  "the scheduler does not prefer reserved capacity",
			nodes: []replacementTestNode{{name: "on-demand-quiet", capacityType: "on-demand", usedGPUs: 1}},
			prepare: func(_ *testing.T, r *GPUPoolCompactionReconciler) {
				r.Allocator.SetPreferReservedCapacity(false)
			},
		},
		{
			name:  "the defrag window closes before a node could come up",
			nodes: []replacementTestNode{busyOnDemand},
			ctx: func() (context.Context, context.CancelFunc) {
				return context.WithTimeout(context.Background(), reservedReplacementMinWindow-time.Minute)
			},
		},
		{
			name:  "a PodDisruptionBudget forbids evicting the workers now",
			nodes: []replacementTestNode{busyOnDemand},
			prepare: func(_ *testing.T, r *GPUPoolCompactionReconciler) {
				pdb := newDefragWorkerPDB()
				pdb.Status.DisruptionsAllowed = 0
				r.KubeClient = clientgofake.NewClientset(pdb)
			},
		},
		{
			name:  "a GPUNodeClaim of the pool is being provisioned",
			nodes: []replacementTestNode{busyOnDemand},
			prepare: func(t *testing.T, _ *GPUPoolCompactionReconciler) {
				pendingGPUNodeStateLock.Lock()
				PendingGPUNodeClaim["pool-a"] = map[string]tfv1.Resource{"claim": {}}
				pendingGPUNodeStateLock.Unlock()
				t.Cleanup(func() {
					pendingGPUNodeStateLock.Lock()
					delete(PendingGPUNodeClaim, "pool-a")
					pendingGPUNodeStateLock.Unlock()
				})
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, pool, recorder, _ := newReplacementTestReconciler(t, tc.canRelocate, tc.nodes...)
			if tc.prepare != nil {
				tc.prepare(t, r)
			}
			ctx, cancel := context.Background(), context.CancelFunc(func() {})
			if tc.ctx != nil {
				ctx, cancel = tc.ctx()
			}
			defer cancel()
			r.runDefragStep(ctx, pool, time.Now())
			if len(recorder.requests) != 0 {
				t.Fatalf("got %d replacement requests, want none", len(recorder.requests))
			}
		})
	}
}

// A node below the threshold whose workers fit nowhere is replaced too; one
// whose workers have a target is drained, not replaced.
func TestRunDefragStep_ReplacementOnlyWhenNothingCanMove(t *testing.T) {
	nodes := []replacementTestNode{
		{name: "on-demand-quiet", capacityType: "on-demand", usedGPUs: 1},
		{name: "on-demand-full", capacityType: "on-demand", usedGPUs: 4},
	}

	r, pool, recorder, simulations := newReplacementTestReconciler(t, false, nodes...)
	r.runDefragStep(context.Background(), pool, time.Now())
	if *simulations != 1 {
		t.Fatalf("only the node below the threshold has possible targets, got %d simulations", *simulations)
	}
	if len(recorder.requests) != 1 || recorder.requests[0].SourceNode != "on-demand-quiet" {
		t.Fatalf("the least used node must be the one to replace, got %+v", recorder.requests)
	}

	r, pool, recorder, _ = newReplacementTestReconciler(t, true, nodes...)
	kubeFake, attempts := newEvictionCountingClientset()
	r.KubeClient = kubeFake
	if result := r.runDefragStep(context.Background(), pool, time.Now()); !result.evictedNode {
		t.Fatalf("a node with a complete plan must be drained")
	}
	if *attempts != 1 {
		t.Fatalf("evictions = %d, want 1", *attempts)
	}
	if len(recorder.requests) != 0 {
		t.Fatalf("a step that moved a worker must not also request a node")
	}
}

// A node the expander requested is empty until its workload arrives. Neither
// the pod of an expansion nor the workers of a replacement are there when
// compaction looks at it.
func TestCheckNodeCompaction_LeavesNodesTheExpanderStillShields(t *testing.T) {
	const protectedUntil = "tensor-fusion.ai/expansion-protected-until"
	ctx := context.Background()
	pool := newDefragTestPool()
	pool.Spec.NodeManagerConfig.ProvisioningMode = tfv1.ProvisioningModeAutoSelect

	objects := make([]ctrlclient.Object, 0, 7)
	objects = append(objects, pool)
	for name, until := range map[string]time.Time{
		"node-shielded": time.Now().Add(10 * time.Minute),
		"node-expired":  time.Now().Add(-time.Minute),
	} {
		gpuNode := newDefragGPUNode(name)
		gpuNode.Labels[testCapacityTypeLabel] = "reserved"
		gpuNode.CreationTimestamp = metav1.NewTime(time.Now().Add(-time.Hour))
		gpuNode.Status.TotalTFlops = resource.MustParse("100")
		gpuNode.Status.TotalVRAM = resource.MustParse("10Gi")
		objects = append(objects, gpuNode,
			&corev1.Node{ObjectMeta: metav1.ObjectMeta{
				Name:        name,
				Labels:      capacityTypeLabels("reserved"),
				Annotations: map[string]string{protectedUntil: until.UTC().Format(time.RFC3339)},
			}},
			gpuWithUsageOnNode(name+"-gpu-0", name, "100", "10Gi"))
	}
	r, c := newDefragControllerTestReconciler(t, objects...)
	primeAllocatorWorkerStore(t, r)

	if err := r.checkNodeCompaction(ctx, pool); err != nil {
		t.Fatalf("compaction: %v", err)
	}
	marked := func(name string) bool {
		node := &corev1.Node{}
		if err := c.Get(ctx, ctrlclient.ObjectKey{Name: name}, node); err != nil {
			t.Fatalf("get node %s: %v", name, err)
		}
		return node.Labels[constants.NodeDeletionMark] == constants.TrueStringValue
	}
	if marked("node-shielded") {
		t.Fatalf("a node that still waits for its workload must not be reclaimed")
	}
	if !marked("node-expired") {
		t.Fatalf("once the shield has run out the empty node is reclaimed like any other")
	}
}

// A busy on-demand node whose workers have no PodDisruptionBudget was skipped
// silently before, for being above the threshold. In a pool without reserved
// capacity it still is: no warning event per node and step.
func TestCollectDefragCandidates_NoPDBWarningAboveThresholdWithoutReservedCapacity(t *testing.T) {
	collect := func(nodes ...replacementTestNode) *defragRunStats {
		r, pool, _, _ := newReplacementTestReconciler(t, false, nodes...)
		r.KubeClient = clientgofake.NewClientset() // no PDB at all
		stats := &defragRunStats{}
		candidates, err := r.collectDefragCandidates(context.Background(), pool, stats)
		if err != nil {
			t.Fatalf("collect: %v", err)
		}
		if len(candidates) != 0 {
			t.Fatalf("workers without a PodDisruptionBudget are never candidates, got %d", len(candidates))
		}
		return stats
	}
	busy := replacementTestNode{name: "on-demand-busy", capacityType: "on-demand", usedGPUs: 3}
	if stats := collect(busy); stats.MissingPDBNodes != 0 {
		t.Fatalf("no reserved capacity in the pool: the node must be skipped silently, got %d reports", stats.MissingPDBNodes)
	}
	if stats := collect(busy, replacementTestNode{name: "reserved", capacityType: "reserved"}); stats.MissingPDBNodes != 1 {
		t.Fatalf("with reserved capacity to move to, the missing PodDisruptionBudget must be reported, got %d", stats.MissingPDBNodes)
	}
}

// A drain is resumed by later reconciles, one worker each. The rule it was
// planned with travels on the source node: a node picked above the threshold
// keeps moving onto reserved capacity only, and an ordinary drain between
// on-demand nodes is never turned into one, whatever the node's load becomes.
func TestDefragSourceMarkerRemembersTheTargetRule(t *testing.T) {
	ctx := context.Background()
	r, c := newDefragControllerTestReconciler(t,
		&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-a"}})
	get := func() *corev1.Node {
		node := &corev1.Node{}
		if err := c.Get(ctx, ctrlclient.ObjectKey{Name: "node-a"}, node); err != nil {
			t.Fatalf("get node: %v", err)
		}
		return node
	}

	if err := r.markNodeDefragSource(ctx, "pool-a", "node-a", false); err != nil {
		t.Fatalf("mark: %v", err)
	}
	if node := get(); node.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue ||
		node.Annotations[defragSourceTargetAnnotation] != "" {
		t.Fatalf("an ordinary drain must carry no target rule, got %v", node.Annotations)
	}
	if err := r.clearNodeDefragSourceMarker(ctx, "node-a"); err != nil {
		t.Fatalf("clear: %v", err)
	}

	if err := r.markNodeDefragSource(ctx, "pool-a", "node-a", true); err != nil {
		t.Fatalf("mark: %v", err)
	}
	if got := get().Annotations[defragSourceTargetAnnotation]; got != defragSourceTargetReserved {
		t.Fatalf("target rule = %q, want %q", got, defragSourceTargetReserved)
	}
	if err := r.clearNodeDefragSourceMarker(ctx, "node-a"); err != nil {
		t.Fatalf("clear: %v", err)
	}
	if node := get(); node.Annotations[defragSourceTargetAnnotation] != "" || node.Labels[constants.DefragSourceNodeLabel] != "" {
		t.Fatalf("clearing the marker must remove the target rule too, got %v", node.Annotations)
	}
}
