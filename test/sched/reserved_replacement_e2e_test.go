package sched

import (
	"fmt"
	"testing"
	"time"

	"github.com/NexusGPU/tensor-fusion/internal/controller"
	"github.com/NexusGPU/tensor-fusion/internal/scheduler/expander"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	policyv1 "k8s.io/api/policy/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	karpv1 "sigs.k8s.io/karpenter/pkg/apis/v1"
)

// These scenarios cover the pool that reserved_capacity_e2e_test.go does not:
// the workers already run on an on-demand node and no node on reserved
// capacity exists, while a capacity reservation sits idle. Defrag has to ask
// for the reserved node itself. Karpenter with the AWS provider and the
// kubelet are simulated, everything else is real, see that file.

// newReplacementEnv is a pool with one on-demand node that runs the given
// number of workers, old enough for defrag and covered by a PodDisruptionBudget.
func newReplacementEnv(
	t *testing.T, nodePoolCapacityTypes []string, reservations map[string]int, workers int,
) (*reservedCapacityEnv, *v1.Node, []*v1.Pod) {
	t.Helper()
	// The NodePool is created with no reservation Karpenter could use, so its
	// first node is on-demand; the reservations are set afterwards.
	env := newReservedCapacityEnv(t, true, nodePoolCapacityTypes, map[string]int{})
	env.compaction.Expander = env.expander
	t.Cleanup(controller.SetReservedReplacementMinWindowForTesting(0))

	onDemand := env.karpenter.provision("claim-od-1")
	require.Equal(t, karpv1.CapacityTypeOnDemand, env.capacityTypeOf(onDemand.Name))
	pods := make([]*v1.Pod, 0, workers)
	for i := 0; i < workers; i++ {
		pod := env.newWorker(fmt.Sprintf("w-%d", i))
		require.Equal(t, onDemand.Name, env.schedule(pod))
		pods = append(pods, pod)
	}
	env.karpenter.reservations = reservations

	require.NoError(t, env.client.Create(env.ctx, &policyv1.PodDisruptionBudget{
		ObjectMeta: metav1.ObjectMeta{Name: "workers", Namespace: rcNamespace},
		Spec: policyv1.PodDisruptionBudgetSpec{
			MaxUnavailable: ptr.To(intstr.FromInt32(1)),
			Selector: &metav1.LabelSelector{
				MatchLabels: map[string]string{constants.LabelComponent: constants.ComponentWorker},
			},
		},
	}))
	env.allowOneDisruption()
	time.Sleep(1200 * time.Millisecond) // workers must be older than MaxDuration
	return env, onDemand, pods
}

// allowOneDisruption does what the disruption controller does once the
// replacement of an evicted Pod is healthy.
func (e *reservedCapacityEnv) allowOneDisruption() {
	e.t.Helper()
	pdb := &policyv1.PodDisruptionBudget{}
	require.NoError(e.t, e.client.Get(e.ctx, client.ObjectKey{Namespace: rcNamespace, Name: "workers"}, pdb))
	pdb.Status = policyv1.PodDisruptionBudgetStatus{
		ObservedGeneration: pdb.Generation, DisruptionsAllowed: 1, CurrentHealthy: 4, DesiredHealthy: 3, ExpectedPods: 4,
	}
	require.NoError(e.t, e.client.Status().Update(e.ctx, pdb))
}

// defragStepRequesting runs one defrag step and returns the NodeClaim it
// created, nil if it created none. The step must not evict anything.
func (e *reservedCapacityEnv) defragStepRequesting() *karpv1.NodeClaim {
	e.t.Helper()
	before := make(map[string]struct{})
	for _, claim := range e.nodeClaims() {
		before[claim.Name] = struct{}{}
	}
	require.False(e.t, e.compaction.RunDefragStepForTesting(e.ctx, e.pool),
		"a step that has no target on reserved capacity must not evict a worker")
	var created []karpv1.NodeClaim
	for _, claim := range e.nodeClaims() {
		if _, existed := before[claim.Name]; !existed {
			created = append(created, claim)
		}
	}
	require.LessOrEqual(e.t, len(created), 1, "one defrag step must create at most one NodeClaim")
	if len(created) == 0 {
		return nil
	}
	return &created[0]
}

func (e *reservedCapacityEnv) nodeMarkedForDeletion(nodeName string) bool {
	e.t.Helper()
	node := &v1.Node{}
	require.NoError(e.t, e.client.Get(e.ctx, client.ObjectKey{Name: nodeName}, node))
	return node.Labels[constants.NodeDeletionMark] == constants.TrueStringValue
}

func (e *reservedCapacityEnv) nodeCount() int {
	e.t.Helper()
	nodes := &v1.NodeList{}
	require.NoError(e.t, e.client.List(e.ctx, nodes))
	return len(nodes.Items)
}

// The customer case: three workers run on an on-demand node (75%, above the
// defrag threshold of 50%), the capacity reservation has one instance left
// that nobody uses. Defrag requests a node in the reservation, moves the
// workers one by one, and the on-demand node is reclaimed.
func TestOnDemandNodeIsReplacedByReservedCapacity(t *testing.T) {
	env, onDemand, pods := newReplacementEnv(t,
		[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved}, map[string]int{"cr-a": 1}, 3)
	karp := env.karpenter

	// --- The request ---------------------------------------------------------
	claim := env.defragStepRequesting()
	require.NotNil(t, claim, "defrag must ask for a node on reserved capacity")
	capacityTypes, _ := requirementValues(claim, karpv1.CapacityTypeLabelKey)
	require.Equal(t, []string{karpv1.CapacityTypeReserved}, capacityTypes,
		"the request must be for reserved capacity only: it may never become another on-demand node")
	require.Equal(t, rcPool, claim.Labels[expander.ReservedReplacementLabel])
	require.Equal(t, rcNodePool, claim.Labels[karpv1.NodePoolLabelKey])
	require.Equal(t, constants.TrueStringValue, claim.Annotations[karpv1.DoNotDisruptAnnotationKey],
		"Karpenter must not consolidate the node away while it is still empty")
	for _, pod := range pods {
		require.NoError(t, env.client.Get(env.ctx, client.ObjectKeyFromObject(pod), &v1.Pod{}),
			"no worker may be evicted before the new node exists (%s)", pod.Name)
	}

	// While the node is starting, further steps wait: no second NodeClaim.
	for i := 0; i < 3; i++ {
		require.Nil(t, env.defragStepRequesting(), "a pending replacement must not be requested again")
	}

	// --- Karpenter launches it into the reservation ---------------------------
	reserved := karp.launch(claim.Name)
	require.NotNil(t, reserved)
	require.Equal(t, karpv1.CapacityTypeReserved, env.capacityTypeOf(reserved.Name))

	// The new node is empty. Neither compaction nor a further defrag step may
	// take it for an idle node to remove or to add another one next to.
	controller.SetTestModeCompactionPeriod()
	time.Sleep(1200 * time.Millisecond) // past the new node protection of compaction
	require.NoError(t, env.compaction.RunNodeCompactionForTesting(env.ctx, env.pool))
	require.False(t, env.nodeMarkedForDeletion(reserved.Name),
		"the replacement node must not be reclaimed before the workers have moved")

	// --- Defrag moves the workers, the scheduler places them ------------------
	remaining := append([]*v1.Pod(nil), pods...)
	for step := 0; len(remaining) > 0; step++ {
		require.Less(t, step, len(pods), "every step must move one worker")
		require.True(t, env.compaction.RunDefragStepForTesting(env.ctx, env.pool), "defrag step %d must evict a worker", step)
		var evicted *v1.Pod
		require.Eventually(t, func() bool {
			for _, pod := range remaining {
				if apierrors.IsNotFound(env.client.Get(env.ctx, client.ObjectKeyFromObject(pod), &v1.Pod{})) {
					evicted = pod
					return true
				}
			}
			return false
		}, 20*time.Second, 50*time.Millisecond, "defrag must evict a worker of the on-demand node")
		env.waitPodsGone(evicted)
		kept := remaining[:0:0]
		for _, pod := range remaining {
			if pod.Name != evicted.Name {
				kept = append(kept, pod)
			}
		}
		remaining = kept

		replacement := env.newWorker(evicted.Name + "-r")
		require.Equal(t, reserved.Name, env.schedule(replacement),
			"the replacement of an evicted worker must land on the reserved node")
		env.allowOneDisruption()
		time.Sleep(1200 * time.Millisecond)
	}
	require.Empty(t, env.allocator.GetNodeWorkerStoreSnapshot()[onDemand.Name], "the on-demand node must be empty now")
	require.Len(t, env.allocator.GetNodeWorkerStoreSnapshot()[reserved.Name], len(pods))

	// --- The on-demand node is given up, the reserved one stays ---------------
	require.NoError(t, env.compaction.RunNodeCompactionForTesting(env.ctx, env.pool))
	require.True(t, env.nodeMarkedForDeletion(onDemand.Name), "the emptied on-demand node must be reclaimed")
	require.False(t, env.nodeMarkedForDeletion(reserved.Name))

	// --- Nothing more happens --------------------------------------------------
	// The workers are on reserved capacity; the empty on-demand node, until it
	// is gone, must not be answered with yet another node.
	for i := 0; i < 2; i++ {
		require.Nil(t, env.defragStepRequesting())
	}
	require.Len(t, karp.launched, 2, "one on-demand node at the start, one reserved node to replace it")
	require.Equal(t, 2, env.nodeCount())
}

// The reservation is full. The request fails at Karpenter, leaves neither a
// node nor a NodeClaim behind, and is not repeated until the backoff is over.
func TestReplacementWithAFullReservationLeavesNothingBehind(t *testing.T) {
	t.Cleanup(expander.SetReservedReplacementTimingForTesting(30*time.Minute, 2*time.Second))
	env, onDemand, pods := newReplacementEnv(t,
		[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved}, map[string]int{"cr-a": 0}, 3)
	karp := env.karpenter

	claim := env.defragStepRequesting()
	require.NotNil(t, claim)
	capacityTypes, _ := requirementValues(claim, karpv1.CapacityTypeLabelKey)
	require.Equal(t, []string{karpv1.CapacityTypeReserved}, capacityTypes)
	require.Nil(t, karp.launch(claim.Name), "the reservation is full: the launch must fail, not fall back to on-demand")

	// Backing off: the next steps create nothing.
	for i := 0; i < 3; i++ {
		require.Nil(t, env.defragStepRequesting(), "a failed replacement must not be retried at once")
	}
	require.Len(t, env.nodeClaims(), 1, "only the NodeClaim of the on-demand node is left")
	require.Equal(t, 1, env.nodeCount())
	for _, pod := range pods {
		current := &v1.Pod{}
		require.NoError(t, env.client.Get(env.ctx, client.ObjectKeyFromObject(pod), current))
		require.Equal(t, onDemand.Name, current.Spec.NodeName, "the workers stay where they are")
	}

	// After the backoff one more attempt is made, and once the reservation
	// has room it succeeds.
	time.Sleep(2200 * time.Millisecond)
	karp.reservations["cr-a"] = 1
	claim = env.defragStepRequesting()
	require.NotNil(t, claim, "after the backoff the replacement is tried again")
	reserved := karp.launch(claim.Name)
	require.NotNil(t, reserved)
	require.Equal(t, karpv1.CapacityTypeReserved, env.capacityTypeOf(reserved.Name))
	require.True(t, env.compaction.RunDefragStepForTesting(env.ctx, env.pool),
		"with the reserved node up defrag starts moving the workers")
}

// A NodePool that does not allow reserved capacity is never asked.
func TestNoReplacementFromANodePoolWithoutReservedCapacity(t *testing.T) {
	env, _, _ := newReplacementEnv(t, []string{karpv1.CapacityTypeOnDemand}, map[string]int{"cr-a": 1}, 3)
	for i := 0; i < 2; i++ {
		require.Nil(t, env.defragStepRequesting())
	}
	require.Len(t, env.nodeClaims(), 1)
	require.Empty(t, env.karpenter.launched[1:], "Karpenter was asked for nothing but the first node")
}
