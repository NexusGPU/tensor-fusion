package expander

import (
	"context"
	"testing"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/tools/events"
	"k8s.io/klog/v2"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	karpv1 "sigs.k8s.io/karpenter/pkg/apis/v1"
)

const (
	awsReservationIDLabel   = "karpenter.k8s.aws/capacity-reservation-id"
	awsReservationTypeLabel = "karpenter.k8s.aws/capacity-reservation-type"
)

func newReservedCapacityTestExpander(t *testing.T) (*NodeExpander, client.Client) {
	t.Helper()
	require.NoError(t, tfv1.AddToScheme(scheme.Scheme))
	k8sClient := fake.NewClientBuilder().WithScheme(scheme.Scheme).Build()
	return &NodeExpander{
		client:                    k8sClient,
		logger:                    klog.Background(),
		inFlightNodes:             make(map[string][]*tfv1.GPU),
		failedExpansionCandidates: make(map[string]map[string]struct{}),
		failedLaunchNodePools:     make(map[string]time.Time),
		preSchedulePods:           make(map[string]*tfv1.AllocRequest),
		preScheduleTimers:         make(map[string]*time.Timer),
		eventRecorder:             &events.FakeRecorder{},
		ctx:                       context.Background(),
	}, k8sClient
}

func newTestNodePool(name string, requirements ...karpv1.NodeSelectorRequirementWithMinValues) *karpv1.NodePool {
	return &karpv1.NodePool{
		ObjectMeta: metav1.ObjectMeta{Name: name},
		Spec: karpv1.NodePoolSpec{Template: karpv1.NodeClaimTemplate{Spec: karpv1.NodeClaimTemplateSpec{
			Requirements: requirements,
			NodeClassRef: &karpv1.NodeClassReference{Group: "karpenter.k8s.aws", Kind: "EC2NodeClass", Name: "default"},
		}}},
	}
}

// newTestSourceNodeClaim is a NodeClaim as Karpenter leaves it after launch:
// the requirements it scheduled with, and the resolved labels.
func newTestSourceNodeClaim(name string, nodePool *karpv1.NodePool, capacityType string,
	requirements ...karpv1.NodeSelectorRequirementWithMinValues) *karpv1.NodeClaim {
	return &karpv1.NodeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name: name,
			Labels: map[string]string{
				karpv1.NodePoolLabelKey:     nodePool.Name,
				karpv1.CapacityTypeLabelKey: capacityType,
			},
			OwnerReferences: []metav1.OwnerReference{{
				APIVersion: "karpenter.sh/v1", Kind: "NodePool", Name: nodePool.Name, UID: nodePool.UID,
				Controller: ptr.To(true),
			}},
		},
		Spec: karpv1.NodeClaimSpec{Requirements: append([]karpv1.NodeSelectorRequirementWithMinValues{
			testKarpenterRequirement(corev1.LabelInstanceTypeStable, corev1.NodeSelectorOpIn, []string{"g6.12xlarge"}),
			testKarpenterRequirement(corev1.LabelTopologyZone, corev1.NodeSelectorOpIn, []string{"us-east-1a"}),
		}, requirements...)},
	}
}

// reservedNarrowing are the requirements Karpenter injects into a NodeClaim it
// schedules into reserved capacity (FinalizeScheduling in Karpenter's
// provisioning scheduler), as the AWS provider spells them.
func reservedNarrowing(reservationIDs ...string) []karpv1.NodeSelectorRequirementWithMinValues {
	return []karpv1.NodeSelectorRequirementWithMinValues{
		testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn, []string{karpv1.CapacityTypeReserved}),
		testKarpenterRequirement(awsReservationIDLabel, corev1.NodeSelectorOpIn, reservationIDs),
		testKarpenterRequirement(awsReservationTypeLabel, corev1.NodeSelectorOpIn, []string{"default"}),
	}
}

// expandFromTemplate creates the NodePool and its source NodeClaim, runs the
// expansion for a new node and returns the NodeClaim the expander created.
func expandFromTemplate(t *testing.T, nodePool *karpv1.NodePool, source *karpv1.NodeClaim, pod *corev1.Pod) (*NodeExpander, *karpv1.NodeClaim, error) {
	t.Helper()
	ctx := context.Background()
	e, k8sClient := newReservedCapacityTestExpander(t)
	require.NoError(t, k8sClient.Create(ctx, nodePool))
	require.NoError(t, k8sClient.Create(ctx, source))
	require.NoError(t, k8sClient.Create(ctx, pod))

	templateNode := createTestNode("template-"+source.Name, source)
	preparedNode, _ := e.prepareNewNodesForScheduleAttempt(templateNode, nil)
	if err := e.createGPUNodeClaim(ctx, pod, preparedNode); err != nil {
		return e, nil, err
	}
	created := &karpv1.NodeClaim{}
	require.NoError(t, k8sClient.Get(ctx, client.ObjectKey{Name: preparedNode.Name}, created))
	return e, created, nil
}

// The NodePool allows reserved and on-demand capacity, the template node was
// launched into a reservation. The new NodeClaim must keep both capacity types
// and must not name the template's reservation: Karpenter then launches into
// any reservation of the NodePool that has room and falls back to on-demand by
// itself when none has.
func TestExpansionFromReservedTemplateKeepsBothCapacityTypes(t *testing.T) {
	nodePool := newTestNodePool("mixed",
		testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn,
			[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved}))
	source := newTestSourceNodeClaim("reserved-source", nodePool, karpv1.CapacityTypeReserved, reservedNarrowing("cr-full")...)
	pod := createTestTensorFusionPod("worker", "default", "100", "1Gi")

	e, created, err := expandFromTemplate(t, nodePool, source, pod)
	require.NoError(t, err)

	requirements := requirementValuesByKey(created.Spec.Requirements)
	require.ElementsMatch(t, []string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved},
		requirements[karpv1.CapacityTypeLabelKey])
	require.NotContains(t, requirements, awsReservationIDLabel, "the template's reservation must not be pinned")
	require.NotContains(t, requirements, awsReservationTypeLabel)
	require.NotContains(t, created.Labels, karpv1.CapacityTypeLabelKey, "the capacity type label is resolved by the provider")

	value, ok := e.inFlightNodeClaims.Load(created.Name)
	require.True(t, ok)
	require.Equal(t, "mixed", value.(inFlightNodeClaim).nodePool)
}

// A NodePool without a capacity type requirement allows every capacity type.
// A copy of the reserved template then asks for reserved or on-demand, never
// for reserved alone (it would fail once the reservations are full) and never
// for spot.
func TestExpansionFromReservedTemplateInUndeclaredNodePoolAllowsOnDemandFallback(t *testing.T) {
	nodePool := newTestNodePool("undeclared")
	source := newTestSourceNodeClaim("reserved-source", nodePool, karpv1.CapacityTypeReserved, reservedNarrowing("cr-1", "cr-2")...)
	pod := createTestTensorFusionPod("worker", "default", "100", "1Gi")

	_, created, err := expandFromTemplate(t, nodePool, source, pod)
	require.NoError(t, err)

	requirements := requirementValuesByKey(created.Spec.Requirements)
	require.ElementsMatch(t, []string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved},
		requirements[karpv1.CapacityTypeLabelKey])
	require.NotContains(t, requirements, awsReservationIDLabel)
	require.NotContains(t, requirements, awsReservationTypeLabel)
}

// The expander never asks for a capacity type the NodePool does not declare:
// Karpenter marks a node whose capacity type its NodePool does not allow as
// drifted and replaces it, which would repeat with every replacement.
func TestExpansionNeverWidensTheNodePoolCapacityTypes(t *testing.T) {
	for name, tc := range map[string]struct {
		poolCapacityTypes []string
		sourceCapacity    string
		sourceExtra       []karpv1.NodeSelectorRequirementWithMinValues
	}{
		"on-demand only pool, on-demand template": {
			poolCapacityTypes: []string{karpv1.CapacityTypeOnDemand},
			sourceCapacity:    karpv1.CapacityTypeOnDemand,
			sourceExtra: []karpv1.NodeSelectorRequirementWithMinValues{
				testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn, []string{karpv1.CapacityTypeOnDemand}),
			},
		},
		"reserved only pool, reserved template": {
			poolCapacityTypes: []string{karpv1.CapacityTypeReserved},
			sourceCapacity:    karpv1.CapacityTypeReserved,
			sourceExtra:       reservedNarrowing("cr-1"),
		},
		"spot and on-demand pool, spot template": {
			poolCapacityTypes: []string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeSpot},
			sourceCapacity:    karpv1.CapacityTypeSpot,
			sourceExtra: []karpv1.NodeSelectorRequirementWithMinValues{
				testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn,
					[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeSpot}),
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			nodePool := newTestNodePool("pool",
				testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn, tc.poolCapacityTypes))
			source := newTestSourceNodeClaim("source", nodePool, tc.sourceCapacity, tc.sourceExtra...)
			pod := createTestTensorFusionPod("worker", "default", "100", "1Gi")

			_, created, err := expandFromTemplate(t, nodePool, source, pod)
			require.NoError(t, err)

			requirements := requirementValuesByKey(created.Spec.Requirements)
			require.ElementsMatch(t, tc.poolCapacityTypes, requirements[karpv1.CapacityTypeLabelKey])
			require.NotContains(t, requirements, awsReservationIDLabel)
		})
	}
}

// A template that is not on reserved capacity is copied as before: the
// expander adds no capacity type requirement of its own.
func TestExpansionFromOnDemandTemplateInUndeclaredNodePoolAddsNoCapacityType(t *testing.T) {
	nodePool := newTestNodePool("undeclared")
	source := newTestSourceNodeClaim("on-demand-source", nodePool, karpv1.CapacityTypeOnDemand)
	pod := createTestTensorFusionPod("worker", "default", "100", "1Gi")

	_, created, err := expandFromTemplate(t, nodePool, source, pod)
	require.NoError(t, err)
	require.NotContains(t, requirementValuesByKey(created.Spec.Requirements), karpv1.CapacityTypeLabelKey)
}

// What the Pod itself requires still narrows the NodeClaim.
func TestExpansionFromReservedTemplateHonorsPodCapacityTypeSelector(t *testing.T) {
	nodePool := newTestNodePool("mixed",
		testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn,
			[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved}))
	source := newTestSourceNodeClaim("reserved-source", nodePool, karpv1.CapacityTypeReserved, reservedNarrowing("cr-1")...)
	pod := createTestTensorFusionPod("worker", "default", "100", "1Gi")
	pod.Spec.NodeSelector = map[string]string{karpv1.CapacityTypeLabelKey: karpv1.CapacityTypeOnDemand}

	_, created, err := expandFromTemplate(t, nodePool, source, pod)
	require.NoError(t, err)
	require.Equal(t, []string{karpv1.CapacityTypeOnDemand},
		requirementValuesByKey(created.Spec.Requirements)[karpv1.CapacityTypeLabelKey])
}

func TestIsResolvedReservationRequirement(t *testing.T) {
	for _, tc := range []struct {
		requirement karpv1.NodeSelectorRequirementWithMinValues
		want        bool
	}{
		{testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn, []string{"reserved"}), true},
		{testKarpenterRequirement(awsReservationIDLabel, corev1.NodeSelectorOpIn, []string{"cr-1"}), true},
		{testKarpenterRequirement(awsReservationTypeLabel, corev1.NodeSelectorOpIn, []string{"default"}), true},
		{testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn, []string{"on-demand"}), false},
		{testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn, []string{"on-demand", "reserved"}), false},
		{testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpNotIn, []string{"reserved"}), false},
		{testKarpenterRequirement("karpenter.k8s.aws/instance-family", corev1.NodeSelectorOpIn, []string{"g6"}), false},
		{testKarpenterRequirement("capacity-reservation-id", corev1.NodeSelectorOpIn, []string{"x"}), false},
		{testKarpenterRequirement("team", corev1.NodeSelectorOpIn, []string{"a"}), false},
	} {
		require.Equal(t, tc.want, isResolvedReservationRequirement(tc.requirement), "%s %s %v",
			tc.requirement.Key, tc.requirement.Operator, tc.requirement.Values)
	}
}

func templateNode(name, nodePool, capacityType string) *corev1.Node {
	labels := map[string]string{}
	if nodePool != "" {
		labels[karpv1.NodePoolLabelKey] = nodePool
	}
	if capacityType != "" {
		labels[karpv1.CapacityTypeLabelKey] = capacityType
	}
	return &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: name, Labels: labels}}
}

func nodeNames(nodes []*corev1.Node) []string {
	names := make([]string, 0, len(nodes))
	for _, node := range nodes {
		names = append(names, node.Name)
	}
	return names
}

func TestOrderExpansionTemplatesTriesReservedCapacityFirst(t *testing.T) {
	e, _ := newReservedCapacityTestExpander(t)
	ordered := e.orderExpansionTemplates([]*corev1.Node{
		templateNode("od-1", "on-demand-pool", "on-demand"),
		templateNode("plain", "", ""),
		templateNode("reserved-1", "reserved-pool", "reserved"),
		templateNode("spot-1", "spot-pool", "spot"),
		templateNode("reserved-2", "reserved-pool", "reserved"),
	})
	require.Equal(t, []string{"reserved-1", "reserved-2", "od-1", "plain", "spot-1"}, nodeNames(ordered),
		"reserved first, everything else in the order it came in")
}

// A NodePool that only allows reserved capacity cannot launch while its
// reservations are full. The next attempts must go to the other NodePools
// instead of being pinned to the preferred one, and come back to it later.
func TestOrderExpansionTemplatesMovesOnFromANodePoolThatFailedToLaunch(t *testing.T) {
	previous := nodePoolLaunchBackoff
	nodePoolLaunchBackoff = time.Hour
	t.Cleanup(func() { nodePoolLaunchBackoff = previous })

	e, _ := newReservedCapacityTestExpander(t)
	nodes := []*corev1.Node{
		templateNode("od-1", "on-demand-pool", "on-demand"),
		templateNode("reserved-1", "reserved-pool", "reserved"),
	}
	require.Equal(t, []string{"reserved-1", "od-1"}, nodeNames(e.orderExpansionTemplates(nodes)))

	// The NodeClaim went away without an InsufficientCapacityError event
	// being found: the NodePool is still set back.
	e.handleTerminatedInFlightNodeClaim("failed-claim", inFlightNodeClaim{
		podKey: client.ObjectKey{Namespace: "default", Name: "gone"}, nodePool: "reserved-pool",
	}, false)
	require.Equal(t, []string{"od-1", "reserved-1"}, nodeNames(e.orderExpansionTemplates(nodes)))

	// Both failed: nothing is excluded, and the NodePool whose failure is
	// older gets the next attempt, so the attempts rotate.
	e.mu.Lock()
	e.failedLaunchNodePools["reserved-pool"] = time.Now().Add(-time.Minute)
	e.mu.Unlock()
	e.markNodePoolLaunchFailed("on-demand-pool")
	require.Equal(t, []string{"reserved-1", "od-1"}, nodeNames(e.orderExpansionTemplates(nodes)))
	e.markNodePoolLaunchFailed("reserved-pool")
	require.Equal(t, []string{"od-1", "reserved-1"}, nodeNames(e.orderExpansionTemplates(nodes)))

	// After the backoff the reserved NodePool is tried first again.
	e.mu.Lock()
	for nodePool := range e.failedLaunchNodePools {
		e.failedLaunchNodePools[nodePool] = time.Now().Add(-2 * time.Hour)
	}
	e.mu.Unlock()
	require.Equal(t, []string{"reserved-1", "od-1"}, nodeNames(e.orderExpansionTemplates(nodes)))
	e.mu.RLock()
	require.Empty(t, e.failedLaunchNodePools, "expired entries are dropped")
	e.mu.RUnlock()
}

func TestOrderExpansionTemplatesKeepsInputOrderWithoutReservedNodes(t *testing.T) {
	e, _ := newReservedCapacityTestExpander(t)
	nodes := []*corev1.Node{
		templateNode("c", "pool", "on-demand"),
		templateNode("a", "pool", "spot"),
		templateNode("b", "", ""),
	}
	require.Equal(t, []string{"c", "a", "b"}, nodeNames(e.orderExpansionTemplates(nodes)))
	require.Equal(t, []string{"c", "a", "b"}, nodeNames(nodes), "the input is not reordered in place")
}

// A NodePool that lists its capacity reservations keeps the whole list on the
// new NodeClaim, and the list does not turn into a label: a NodeClaim label is
// a requirement to Karpenter, and would pin the node to one reservation.
func TestExpansionDoesNotPinANodePoolDeclaredReservationList(t *testing.T) {
	nodePool := newTestNodePool("pool",
		testKarpenterRequirement(karpv1.CapacityTypeLabelKey, corev1.NodeSelectorOpIn,
			[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved}),
		testKarpenterRequirement(awsReservationIDLabel, corev1.NodeSelectorOpIn, []string{"cr-1", "cr-2"}),
		testKarpenterRequirement("servicegroup", corev1.NodeSelectorOpIn, []string{"ai-gpu"}),
	)
	source := newTestSourceNodeClaim("source", nodePool, karpv1.CapacityTypeReserved, reservedNarrowing("cr-1")...)
	pod := createTestTensorFusionPod("worker", "default", "100", "1Gi")

	_, created, err := expandFromTemplate(t, nodePool, source, pod)
	require.NoError(t, err)

	requirements := requirementValuesByKey(created.Spec.Requirements)
	require.ElementsMatch(t, []string{"cr-1", "cr-2"}, requirements[awsReservationIDLabel])
	require.NotContains(t, created.Labels, awsReservationIDLabel)
	require.Equal(t, "ai-gpu", created.Labels["servicegroup"], "other custom requirements still become labels")
}
