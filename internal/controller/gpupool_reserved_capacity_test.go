package controller

import (
	"context"
	"testing"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	clientgofake "k8s.io/client-go/kubernetes/fake"
	fwk "k8s.io/kube-scheduler/framework"
	ctrlclient "sigs.k8s.io/controller-runtime/pkg/client"
)

const testCapacityTypeLabel = "karpenter.sh/capacity-type"

func capacityTypeLabels(capacityType string) map[string]string {
	if capacityType == "" {
		return nil
	}
	return map[string]string{testCapacityTypeLabel: capacityType}
}

// ---- Strategy #1: which empty nodes are given up ------------------------

func TestCompactionOrder_GivesUpHourlyBilledNodesBeforeReservedOnes(t *testing.T) {
	gpuNode := func(name, capacityType string) tfv1.GPUNode {
		return tfv1.GPUNode{ObjectMeta: metav1.ObjectMeta{Name: name, Labels: capacityTypeLabels(capacityType)}}
	}
	ordered := compactionOrder([]tfv1.GPUNode{
		gpuNode("a-reserved", "reserved"),
		gpuNode("b-spot", "spot"),
		gpuNode("c-on-demand", "on-demand"),
		gpuNode("d-reserved", "reserved"),
		gpuNode("e-unlabeled", ""),
		gpuNode("f-on-demand", "on-demand"),
	})
	got := make([]string, 0, len(ordered))
	for _, node := range ordered {
		got = append(got, node.Name)
	}
	want := []string{"c-on-demand", "e-unlabeled", "f-on-demand", "b-spot", "a-reserved", "d-reserved"}
	if len(got) != len(want) {
		t.Fatalf("order = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("order = %v, want %v", got, want)
		}
	}
}

func TestCompactionOrder_KeepsListOrderWithoutCapacityTypeLabels(t *testing.T) {
	nodes := []tfv1.GPUNode{
		{ObjectMeta: metav1.ObjectMeta{Name: "node-2"}},
		{ObjectMeta: metav1.ObjectMeta{Name: "node-0"}},
		{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
	}
	ordered := compactionOrder(nodes)
	for i := range nodes {
		if ordered[i] != &nodes[i] {
			t.Fatalf("position %d = %s, want %s", i, ordered[i].Name, nodes[i].Name)
		}
	}
}

// Two empty nodes, and the warm-up capacity of the pool lets only one of them
// go. The reserved node sorts first by name, so list order alone would give it
// up and keep paying for the on-demand node.
func TestCheckNodeCompaction_KeepsReservedNodeAsWarmCapacity(t *testing.T) {
	ctx := context.Background()
	const reservedNode, onDemandNode = "node-a-reserved", "node-b-on-demand"

	pool := newDefragTestPool()
	pool.Spec.NodeManagerConfig.ProvisioningMode = tfv1.ProvisioningModeAutoSelect
	pool.Spec.CapacityConfig = &tfv1.CapacityConfig{WarmResources: &tfv1.GPUOrCPUResourceUnit{
		TFlops: resource.MustParse("400"),
		VRAM:   resource.MustParse("40Gi"),
	}}

	objects := make([]ctrlclient.Object, 0, 16)
	objects = append(objects, pool)
	for node, capacityType := range map[string]string{reservedNode: "reserved", onDemandNode: "on-demand"} {
		gpuNode := newDefragGPUNode(node)
		// The GPUNode mirrors the capacity type label of its Node.
		gpuNode.Labels[testCapacityTypeLabel] = capacityType
		gpuNode.CreationTimestamp = metav1.NewTime(time.Now().Add(-time.Hour))
		gpuNode.Status.TotalTFlops = resource.MustParse("400")
		gpuNode.Status.TotalVRAM = resource.MustParse("40Gi")
		objects = append(objects, gpuNode,
			&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: node, Labels: capacityTypeLabels(capacityType)}})
		for _, gpu := range []string{"gpu-0", "gpu-1", "gpu-2", "gpu-3"} {
			objects = append(objects, gpuWithUsageOnNode(node+"-"+gpu, node, "100", "10Gi"))
		}
	}

	r, c := newDefragControllerTestReconciler(t, objects...)
	primeAllocatorWorkerStore(t, r)

	if err := r.checkNodeCompaction(ctx, pool); err != nil {
		t.Fatalf("compaction: %v", err)
	}

	marked := func(name string) bool {
		t.Helper()
		node := &corev1.Node{}
		if err := c.Get(ctx, ctrlclient.ObjectKey{Name: name}, node); err != nil {
			t.Fatalf("get node %s: %v", name, err)
		}
		return node.Labels[constants.NodeDeletionMark] == constants.TrueStringValue
	}
	if !marked(onDemandNode) {
		t.Fatalf("the empty on-demand node must be given up")
	}
	if marked(reservedNode) {
		t.Fatalf("the reserved node must stay as the warm capacity of the pool")
	}
}

// Without warm-up capacity to keep, every empty node still goes, reserved or
// not: the order decides who stays, not whether nodes are reclaimed.
func TestCheckNodeCompaction_StillReclaimsEmptyReservedNodes(t *testing.T) {
	ctx := context.Background()
	const reservedNode = "node-reserved"

	pool := newDefragTestPool()
	pool.Spec.NodeManagerConfig.ProvisioningMode = tfv1.ProvisioningModeAutoSelect
	gpuNode := newDefragGPUNode(reservedNode)
	gpuNode.Labels[testCapacityTypeLabel] = "reserved"
	gpuNode.CreationTimestamp = metav1.NewTime(time.Now().Add(-time.Hour))
	gpuNode.Status.TotalTFlops = resource.MustParse("100")
	gpuNode.Status.TotalVRAM = resource.MustParse("10Gi")

	r, c := newDefragControllerTestReconciler(t, pool, gpuNode,
		&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: reservedNode, Labels: capacityTypeLabels("reserved")}},
		gpuWithUsageOnNode(reservedNode+"-gpu-0", reservedNode, "100", "10Gi"))
	primeAllocatorWorkerStore(t, r)

	if err := r.checkNodeCompaction(ctx, pool); err != nil {
		t.Fatalf("compaction: %v", err)
	}
	node := &corev1.Node{}
	if err := c.Get(ctx, ctrlclient.ObjectKey{Name: reservedNode}, node); err != nil {
		t.Fatalf("get node: %v", err)
	}
	if node.Labels[constants.NodeDeletionMark] != constants.TrueStringValue {
		t.Fatalf("an empty reserved node with nothing to keep it for must still be reclaimed")
	}
}

// ---- Strategy #2: defrag source order -----------------------------------

func TestSortDefragCandidates_DrainsHourlyBilledNodesFirst(t *testing.T) {
	candidates := []*defragCandidate{
		{nodeName: "reserved-10", utilizationScore: 10, reservedCapacity: true},
		{nodeName: "on-demand-35", utilizationScore: 35},
		{nodeName: "reserved-5", utilizationScore: 5, reservedCapacity: true},
		{nodeName: "on-demand-20", utilizationScore: 20},
	}
	sortDefragCandidates(candidates)
	want := []string{"on-demand-20", "on-demand-35", "reserved-5", "reserved-10"}
	for i, cand := range candidates {
		if cand.nodeName != want[i] {
			t.Fatalf("position %d = %s, want %s", i, cand.nodeName, want[i])
		}
	}
}

func TestCollectDefragCandidates_OrdersByCapacityTypeThenUtilization(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	objects := make([]ctrlclient.Object, 0, 16)
	objects = append(objects, pool)
	// Both nodes have one of four GPUs in use, so utilization ties and only
	// the capacity type can order them. The reserved node lists first.
	for node, capacityType := range map[string]string{"node-a-reserved": "reserved", "node-b-on-demand": "on-demand"} {
		objects = append(objects,
			&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: node, Labels: capacityTypeLabels(capacityType)}},
			newDefragGPUNode(node),
			newDefragWorkerPod("worker-"+node, node, now.Add(-2*time.Hour)))
		objects = append(objects, newDefragNodeGPUs(node)...)
	}

	collect := func(t *testing.T, preferReserved bool) []*defragCandidate {
		t.Helper()
		r, _ := newDefragControllerTestReconciler(t, objects...)
		r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
		primeAllocatorWorkerStore(t, r)
		r.Allocator.SetPreferReservedCapacity(preferReserved)
		candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
		if err != nil {
			t.Fatalf("collect defrag candidates: %v", err)
		}
		if len(candidates) != 2 {
			t.Fatalf("got %d candidates, want 2", len(candidates))
		}
		return candidates
	}

	candidates := collect(t, true)
	if candidates[0].nodeName != "node-b-on-demand" || candidates[0].reservedCapacity {
		t.Fatalf("first candidate = %+v, want the on-demand node", candidates[0])
	}
	if candidates[1].nodeName != "node-a-reserved" || !candidates[1].reservedCapacity {
		t.Fatalf("second candidate = %+v, want the reserved node", candidates[1])
	}

	// With the scheduler preference switched off, defrag must not tell the
	// two kinds apart: it would plan moves the scheduler does not make.
	candidates = collect(t, false)
	for _, cand := range candidates {
		if cand.reservedCapacity {
			t.Fatalf("candidate %s is treated as reserved although the preference is off", cand.nodeName)
		}
	}
	if candidates[0].nodeName != "node-a-reserved" {
		t.Fatalf("with the preference off the list order must be kept, got %s first", candidates[0].nodeName)
	}
}

// ---- Strategy #2: where workers may flow --------------------------------

func TestDefragTargetDirectionGate(t *testing.T) {
	budget := func(used, total int, reserved bool) *nodeBudget {
		return &nodeBudget{usedGPUs: used, totalGPUs: total, reservedCapacity: reserved}
	}
	cases := []struct {
		name         string
		source       defragSource
		target       *nodeBudget
		wantOK       bool
		wantCategory string
	}{
		{
			name:   "hourly to busier hourly node: allowed as before",
			source: defragSource{utilization: 25}, target: budget(2, 4, false), wantOK: true,
		},
		{
			name:   "hourly to emptier hourly node: monotonicity still applies",
			source: defragSource{utilization: 50}, target: budget(1, 4, false), wantCategory: "monotonicity",
		},
		{
			name:   "hourly to emptier reserved node: exempt, this is the move that saves money",
			source: defragSource{utilization: 50}, target: budget(1, 4, true), wantOK: true,
		},
		{
			name:   "hourly to empty reserved node",
			source: defragSource{utilization: 25}, target: budget(0, 4, true), wantOK: true,
		},
		{
			name:   "reserved to busier hourly node: never, even though it is more loaded",
			source: defragSource{utilization: 25, reservedCapacity: true}, target: budget(3, 4, false), wantCategory: "capacity-type",
		},
		{
			name:   "reserved to busier reserved node: allowed",
			source: defragSource{utilization: 25, reservedCapacity: true}, target: budget(2, 4, true), wantOK: true,
		},
		{
			name:   "reserved to emptier reserved node: monotonicity applies within reserved capacity",
			source: defragSource{utilization: 50, reservedCapacity: true}, target: budget(1, 4, true), wantCategory: "monotonicity",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			category, reason, ok := defragTargetDirectionGate(tc.source, tc.target)
			if ok != tc.wantOK {
				t.Fatalf("ok = %v (%s: %s), want %v", ok, category, reason, tc.wantOK)
			}
			if !ok && category != tc.wantCategory {
				t.Fatalf("category = %q, want %q", category, tc.wantCategory)
			}
			if !ok && reason == "" {
				t.Fatalf("a rejection must carry a reason for the diagnostics")
			}
		})
	}
}

// Workers may flow hourly -> reserved and never back, and within one kind only
// toward a node that is at least as loaded. Whatever the loads are, two nodes
// can therefore never both accept each other's workers unless they are equally
// loaded nodes of the same kind; anything else would let defrag move a worker
// back and forth.
func TestDefragTargetDirectionGate_NeverAllowsBothDirections(t *testing.T) {
	type node struct {
		used     int
		reserved bool
	}
	const total = 4
	var nodes []node
	for used := 0; used <= total; used++ {
		nodes = append(nodes, node{used, false}, node{used, true})
	}
	allowed := func(from, to node) bool {
		source := defragSource{utilization: gpuUtilizationPercent(from.used, total), reservedCapacity: from.reserved}
		_, _, ok := defragTargetDirectionGate(source, &nodeBudget{usedGPUs: to.used, totalGPUs: total, reservedCapacity: to.reserved})
		return ok
	}
	for _, a := range nodes {
		for _, b := range nodes {
			if a == b {
				continue
			}
			if allowed(a, b) && allowed(b, a) && (a.reserved != b.reserved || a.used != b.used) {
				t.Fatalf("workers may flow both ways between %+v and %+v", a, b)
			}
		}
	}
}

func TestBetterDefragTarget(t *testing.T) {
	cases := []struct {
		name                  string
		reserved              bool
		score                 int
		hasBest, bestReserved bool
		bestScore             int
		want                  bool
	}{
		{name: "first fitting target", score: 0, want: true},
		{name: "reserved beats a higher scoring hourly node", reserved: true, score: 1, hasBest: true, bestScore: 99, want: true},
		{name: "hourly never beats reserved", score: 99, hasBest: true, bestReserved: true, bestScore: 1},
		{name: "same kind, higher score wins", score: 60, hasBest: true, bestScore: 50, want: true},
		{name: "same kind, equal score keeps the first", score: 50, hasBest: true, bestScore: 50},
		{name: "both reserved, higher score wins", reserved: true, score: 60, hasBest: true, bestReserved: true, bestScore: 50, want: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := betterDefragTarget(tc.reserved, tc.score, tc.hasBest, tc.bestReserved, tc.bestScore); got != tc.want {
				t.Fatalf("betterDefragTarget = %v, want %v", got, tc.want)
			}
		})
	}
}

// ---- Strategy #2: empty reserved nodes as targets ------------------------

func TestBuildDefragNodeBudgets_EmptyReservedNodeIsATargetOnlyWhenAllowed(t *testing.T) {
	const pool = "pool-a"
	source := testDefragNodeSource
	emptyReserved, emptyOnDemand, busyReserved := "node-empty-reserved", "node-empty-on-demand", "node-busy-reserved"

	nodeGpuStore := map[string]map[string]*tfv1.GPU{
		source:        {"src-gpu-0": gpuWithUsageOnNode("src-gpu-0", source, "50", "5Gi")},
		emptyReserved: {"er-gpu-0": gpuFullyFreeOnNode("er-gpu-0", emptyReserved)},
		emptyOnDemand: {"eo-gpu-0": gpuFullyFreeOnNode("eo-gpu-0", emptyOnDemand)},
		busyReserved:  {"br-gpu-0": gpuWithUsageOnNode("br-gpu-0", busyReserved, "60", "6Gi")},
	}
	lister := &fakeNodeInfoLister{infos: map[string]fwk.NodeInfo{
		source:        newFrameworkNodeInfo(source, capacityTypeLabels("on-demand"), nil),
		emptyReserved: newFrameworkNodeInfo(emptyReserved, capacityTypeLabels("reserved"), nil),
		emptyOnDemand: newFrameworkNodeInfo(emptyOnDemand, capacityTypeLabels("on-demand"), nil),
		busyReserved:  newFrameworkNodeInfo(busyReserved, capacityTypeLabels("reserved"), nil),
	}}

	r, _ := newDefragControllerTestReconciler(t)
	hourlySource := &defragCandidate{nodeName: source}
	reservedSource := &defragCandidate{nodeName: source, reservedCapacity: true}

	budgets, _, _ := buildDefragNodeBudgets(pool, source, nodeGpuStore, nil, lister, r.defragEmptyTargetPolicy(hourlySource, true))
	if nb, ok := budgets[emptyReserved]; !ok || !nb.reservedCapacity {
		t.Fatalf("an empty reserved node must be a target for an hourly billed source, got %+v", budgets)
	}
	if _, ok := budgets[emptyOnDemand]; ok {
		t.Fatalf("an empty on-demand node is never a target")
	}
	if nb, ok := budgets[busyReserved]; !ok || !nb.reservedCapacity {
		t.Fatalf("busy reserved node missing or not marked reserved: %+v", budgets)
	}

	// Moving between reserved nodes onto an empty one only swaps machines.
	budgets, _, _ = buildDefragNodeBudgets(pool, source, nodeGpuStore, nil, lister, r.defragEmptyTargetPolicy(reservedSource, true))
	if _, ok := budgets[emptyReserved]; ok {
		t.Fatalf("an empty reserved node is no target for a reserved source")
	}

	// With the scheduler preference off, nothing changes from before.
	budgets, _, _ = buildDefragNodeBudgets(pool, source, nodeGpuStore, nil, lister, r.defragEmptyTargetPolicy(hourlySource, false))
	if _, ok := budgets[emptyReserved]; ok {
		t.Fatalf("with the preference off an empty node is never a target")
	}

	// Compaction already picked the empty reserved node for removal: defrag
	// must not send workers to a node that is about to go.
	r.markDeletionNodes = map[string]compactionNodeMarker{emptyReserved: {poolName: pool}}
	budgets, _, _ = buildDefragNodeBudgets(pool, source, nodeGpuStore, nil, lister, r.defragEmptyTargetPolicy(hourlySource, true))
	if _, ok := budgets[emptyReserved]; ok {
		t.Fatalf("a node compaction is removing must not become a defrag target")
	}
}
