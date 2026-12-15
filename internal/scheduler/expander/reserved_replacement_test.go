package expander

import (
	"context"
	"testing"
	"time"

	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
	karpv1 "sigs.k8s.io/karpenter/pkg/apis/v1"
)

func TestNodePoolOffersReservedCapacity(t *testing.T) {
	capacityType := func(operator corev1.NodeSelectorOperator, values ...string) []karpv1.NodeSelectorRequirementWithMinValues {
		return []karpv1.NodeSelectorRequirementWithMinValues{
			testKarpenterRequirement(karpv1.CapacityTypeLabelKey, operator, values),
		}
	}
	cases := []struct {
		name            string
		requirements    []karpv1.NodeSelectorRequirementWithMinValues
		hasReservedNode bool
		want            bool
	}{
		{name: "names reserved", requirements: capacityType(corev1.NodeSelectorOpIn, "reserved", "on-demand"), want: true},
		{name: "reserved only", requirements: capacityType(corev1.NodeSelectorOpIn, "reserved"), want: true},
		{name: "on-demand and spot", requirements: capacityType(corev1.NodeSelectorOpIn, "on-demand", "spot")},
		{
			name:         "on-demand and spot, even with a reserved node left over from an older NodePool spec",
			requirements: capacityType(corev1.NodeSelectorOpIn, "on-demand", "spot"), hasReservedNode: true,
		},
		{name: "excludes reserved", requirements: capacityType(corev1.NodeSelectorOpNotIn, "reserved"), hasReservedNode: true},
		{name: "says nothing, no reserved node seen"},
		{name: "says nothing, runs a reserved node", hasReservedNode: true, want: true},
		{name: "excludes spot only, no reserved node seen", requirements: capacityType(corev1.NodeSelectorOpNotIn, "spot")},
		{name: "excludes spot only, runs a reserved node", requirements: capacityType(corev1.NodeSelectorOpNotIn, "spot"), hasReservedNode: true, want: true},
		{name: "must not exist", requirements: capacityType(corev1.NodeSelectorOpDoesNotExist), hasReservedNode: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, nodePoolOffersReservedCapacity(tc.requirements, tc.hasReservedNode))
		})
	}
}

func replacementWorker(name string) *corev1.Pod {
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: name, UID: "uid-" + "worker"},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: "main",
			Resources: corev1.ResourceRequirements{Requests: corev1.ResourceList{
				corev1.ResourceCPU:    resource.MustParse("2"),
				corev1.ResourceMemory: resource.MustParse("4Gi"),
			}},
		}}},
	}
	return pod
}

// requestReplacementFromTemplate runs the NodeClaim creation of a replacement
// for two workers, with the NodePool and source NodeClaim given.
func requestReplacementFromTemplate(
	t *testing.T, nodePool *karpv1.NodePool, source *karpv1.NodeClaim,
) (*NodeExpander, *karpv1.NodeClaim, error) {
	t.Helper()
	ctx := context.Background()
	e, k8sClient := newReservedCapacityTestExpander(t)
	require.NoError(t, k8sClient.Create(ctx, nodePool))
	require.NoError(t, k8sClient.Create(ctx, source))

	req := &ReservedReplacementRequest{
		Pool: "pool-a", SourceNode: "node-on-demand",
		Pods: []*corev1.Pod{replacementWorker("worker-0"), replacementWorker("worker-1")},
	}
	preparedNode, _ := e.prepareNewNodesForScheduleAttempt(createTestNode("template-"+source.Name, source), nil)
	if err := e.createKarpenterNodeClaim(ctx, req.Pods[0], preparedNode, source, req); err != nil {
		created := &karpv1.NodeClaim{}
		getErr := k8sClient.Get(ctx, client.ObjectKey{Name: preparedNode.Name}, created)
		require.True(t, apierrors.IsNotFound(getErr), "a failed request must not leave a NodeClaim behind")
		return e, nil, err
	}
	created := &karpv1.NodeClaim{}
	require.NoError(t, k8sClient.Get(ctx, client.ObjectKey{Name: preparedNode.Name}, created))
	return e, created, nil
}

// A replacement must be launched into a capacity reservation or not at all,
// whatever else the NodePool allows and wherever the template node runs.
func TestReplacementNodeClaimAsksForReservedCapacityOnly(t *testing.T) {
	both := testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn,
		[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved})
	nodePool := newTestNodePool("gpu", both)
	templates := map[string]*karpv1.NodeClaim{
		"on-demand template": newTestSourceNodeClaim("source", nodePool, karpv1.CapacityTypeOnDemand, both),
		"reserved template":  newTestSourceNodeClaim("source", nodePool, karpv1.CapacityTypeReserved, reservedNarrowing("cr-a")...),
	}
	for name, source := range templates {
		t.Run(name, func(t *testing.T) {
			e, created, err := requestReplacementFromTemplate(t, nodePool.DeepCopy(), source)
			require.NoError(t, err)

			capacityTypes := requirementValuesOf(created, karpv1.CapacityTypeLabelKey)
			require.Equal(t, []string{karpv1.CapacityTypeReserved}, capacityTypes)
			require.Empty(t, requirementValuesOf(created, awsReservationIDLabel),
				"the claim must be free to land in any reservation of the NodePool")
			require.Empty(t, requirementValuesOf(created, corev1.LabelInstanceTypeStable))

			require.Equal(t, "pool-a", created.Labels[ReservedReplacementLabel])
			require.Equal(t, "gpu", created.Labels[karpv1.NodePoolLabelKey])
			require.Equal(t, created.Name, created.Labels[constants.KarpenterExpansionLabel],
				"the label the protection release selects on")

			// Shielded from consolidation, by its deadline only.
			require.Equal(t, constants.TrueStringValue, created.Annotations[karpv1.DoNotDisruptAnnotationKey])
			require.True(t, IsExpansionProtected(created.Annotations, time.Now()))
			require.False(t, IsExpansionProtected(created.Annotations, time.Now().Add(reservedReplacementPendingTTL+time.Second)))
			require.Empty(t, e.expansionProtectionEnded(context.Background(), created.Annotations, "", time.Now()),
				"no pod to wait for: the shield must hold until the deadline")
			require.Equal(t, "deadline passed", e.expansionProtectionEnded(context.Background(), created.Annotations, "",
				time.Now().Add(reservedReplacementPendingTTL+time.Second)))

			// Sized for all the workers.
			cpu := created.Spec.Resources.Requests[corev1.ResourceCPU]
			pods := created.Spec.Resources.Requests[corev1.ResourcePods]
			require.Equal(t, "4", cpu.String())
			require.Equal(t, "2", pods.String())

			// No pod is parked on a node that may never exist.
			inFlight := 0
			e.inFlightNodeClaims.Range(func(_, _ any) bool { inFlight++; return true })
			require.Zero(t, inFlight)
			require.Empty(t, e.inFlightNodes)
			require.Empty(t, e.preSchedulePods)
		})
	}
}

func TestReplacementIsRefusedByANodePoolWithoutReservedCapacity(t *testing.T) {
	onDemand := testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn,
		[]string{karpv1.CapacityTypeOnDemand})
	nodePool := newTestNodePool("gpu", onDemand)
	_, created, err := requestReplacementFromTemplate(t, nodePool,
		newTestSourceNodeClaim("source", nodePool, karpv1.CapacityTypeOnDemand, onDemand))
	require.Error(t, err)
	require.Nil(t, created)
}

func requirementValuesOf(claim *karpv1.NodeClaim, key string) []string {
	var values []string
	for _, requirement := range claim.Spec.Requirements {
		if requirement.Key == key {
			values = append(values, requirement.Values...)
		}
	}
	return values
}

// replacementClaim is a replacement NodeClaim that was requested a minute ago.
func replacementClaim(name, pool string) *karpv1.NodeClaim {
	return &karpv1.NodeClaim{ObjectMeta: metav1.ObjectMeta{
		Name:              name,
		Labels:            map[string]string{ReservedReplacementLabel: pool},
		CreationTimestamp: metav1.NewTime(time.Now().Add(-time.Minute)),
	}}
}

// One replacement per pool is pending at a time, and what is pending is read
// from the cluster: an expander that has just started knows nothing else.
func TestSettleReservedReplacementsReadsPendingClaimsFromTheCluster(t *testing.T) {
	ctx := context.Background()
	e, k8sClient := newReservedCapacityTestExpander(t)
	e.allocator = gpuallocator.NewGpuAllocator(ctx, nil, k8sClient, time.Minute)

	require.NoError(t, k8sClient.Create(ctx, replacementClaim("young", "pool-a")))
	require.NoError(t, k8sClient.Create(ctx, replacementClaim("other-pool", "pool-b")))

	pending, err := e.settleReservedReplacements(ctx, "pool-a", time.Now())
	require.NoError(t, err)
	require.Equal(t, "young", pending)

	// Past the pending TTL the claim no longer holds up the pool.
	pending, err = e.settleReservedReplacements(ctx, "pool-a", time.Now().Add(reservedReplacementPendingTTL))
	require.NoError(t, err)
	require.Empty(t, pending)

	pending, err = e.settleReservedReplacements(ctx, "pool-c", time.Now())
	require.NoError(t, err)
	require.Empty(t, pending)
}

// A replacement that Karpenter could not launch (the reservation is full) or
// that never received a worker backs the pool off, longer every time.
func TestReservedReplacementBacksOffAfterAnUnusedNode(t *testing.T) {
	ctx := context.Background()
	e, k8sClient := newReservedCapacityTestExpander(t)
	e.allocator = gpuallocator.NewGpuAllocator(ctx, nil, k8sClient, time.Minute)
	now := time.Now()

	request := func(name string) {
		e.mu.Lock()
		state := e.reservedReplacementStateOf("pool-a")
		state.claim, state.settled = name, false
		e.mu.Unlock()
	}
	backoffAt := func(at time.Time) (time.Duration, bool) {
		until, backingOff := e.reservedReplacementBackoffUntil("pool-a", at)
		return until.Sub(at), backingOff
	}

	_, backingOff := backoffAt(now)
	require.False(t, backingOff, "a pool that never asked is not backing off")

	// The NodeClaim is gone: Karpenter deleted it for lack of capacity.
	request("claim-1")
	pending, err := e.settleReservedReplacements(ctx, "pool-a", now)
	require.NoError(t, err)
	require.Empty(t, pending)
	left, backingOff := backoffAt(now)
	require.True(t, backingOff)
	require.Equal(t, reservedReplacementBackoff, left)

	// Settling again must not count the same failure twice.
	_, err = e.settleReservedReplacements(ctx, "pool-a", now)
	require.NoError(t, err)
	left, _ = backoffAt(now)
	require.Equal(t, reservedReplacementBackoff, left)

	// A second failure in a row doubles the wait, up to the maximum.
	request("claim-2")
	_, err = e.settleReservedReplacements(ctx, "pool-a", now)
	require.NoError(t, err)
	left, _ = backoffAt(now)
	require.Equal(t, 2*reservedReplacementBackoff, left)
	for i := 3; i < 12; i++ {
		request("claim-n")
		_, err = e.settleReservedReplacements(ctx, "pool-a", now)
		require.NoError(t, err)
	}
	left, _ = backoffAt(now)
	require.Equal(t, reservedReplacementMaxBackoff, left)
	_, backingOff = backoffAt(now.Add(reservedReplacementMaxBackoff))
	require.False(t, backingOff, "the backoff ends")

	// A claim that is still young is pending, not failed.
	require.NoError(t, k8sClient.Create(ctx, replacementClaim("claim-young", "pool-a")))
	before := e.reservedReplacements["pool-a"].failures
	request("claim-young")
	pending, err = e.settleReservedReplacements(ctx, "pool-a", time.Now())
	require.NoError(t, err)
	require.Equal(t, "claim-young", pending)
	require.Equal(t, before, e.reservedReplacements["pool-a"].failures)
	// It outlives the pending TTL without a worker: that is a failure too.
	_, err = e.settleReservedReplacements(ctx, "pool-a", time.Now().Add(reservedReplacementPendingTTL))
	require.NoError(t, err)
	require.Equal(t, before+1, e.reservedReplacements["pool-a"].failures)
}

func TestRequestReservedReplacementRefusesEarly(t *testing.T) {
	ctx := context.Background()
	e, k8sClient := newReservedCapacityTestExpander(t)
	e.allocator = gpuallocator.NewGpuAllocator(ctx, nil, k8sClient, time.Minute)
	req := ReservedReplacementRequest{Pool: "pool-a", SourceNode: "node", Pods: []*corev1.Pod{replacementWorker("w")}}
	claims := func() int {
		list := &karpv1.NodeClaimList{}
		require.NoError(t, k8sClient.List(ctx, list))
		return len(list.Items)
	}

	// No NodePool offers reserved capacity: nothing is simulated or created.
	require.NoError(t, k8sClient.Create(ctx, newTestNodePool("gpu",
		testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn, []string{karpv1.CapacityTypeOnDemand}))))
	result, err := e.RequestReservedReplacement(ctx, req)
	require.NoError(t, err)
	require.Empty(t, result.NodeClaim)
	require.Contains(t, result.Reason, "no Karpenter NodePool offers reserved capacity")

	// A node expansion for pending pods is in flight.
	e.inFlightNodes["new-node"] = nil
	result, err = e.RequestReservedReplacement(ctx, req)
	require.NoError(t, err)
	require.Contains(t, result.Reason, "in flight")
	delete(e.inFlightNodes, "new-node")

	// A replacement of the pool is pending.
	require.NoError(t, k8sClient.Create(ctx, replacementClaim("pending", "pool-a")))
	result, err = e.RequestReservedReplacement(ctx, req)
	require.NoError(t, err)
	require.Contains(t, result.Reason, "pending")

	// The scheduler does not prefer reserved capacity.
	e.allocator.SetPreferReservedCapacity(false)
	result, err = e.RequestReservedReplacement(ctx, req)
	require.NoError(t, err)
	require.Contains(t, result.Reason, "preferReservedCapacity")

	require.Equal(t, 1, claims(), "none of the refusals may create a NodeClaim")
}
