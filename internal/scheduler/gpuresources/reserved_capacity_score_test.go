package gpuresources

import (
	"context"
	"testing"

	"github.com/NexusGPU/tensor-fusion/internal/config"
	"github.com/NexusGPU/tensor-fusion/internal/indexallocator"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	schedulerframework "k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

const capacityTypeLabel = "karpenter.sh/capacity-type"

type scoredNode struct {
	name         string
	capacityType string // "" leaves the node without the label
	placement    int    // the GPU placement score Score returns for the node
}

// scoreAndNormalize runs the Score stage as the framework does: Score for
// every node, then NormalizeScore over the whole list.
func scoreAndNormalize(t *testing.T, plugin *GPUFit, pod *v1.Pod, nodes []scoredNode) map[string]int64 {
	t.Helper()
	ctx := context.Background()

	gpuScores := make(map[string]map[string]int, len(nodes))
	for _, node := range nodes {
		gpuScores[node.name] = map[string]int{"gpu-" + node.name: node.placement}
	}
	state := schedulerframework.NewCycleState()
	state.Write(CycleStateGPUSchedulingResult, &GPUSchedulingStateData{ValidNodeGPUScore: gpuScores})

	scores := make(fwk.NodeScoreList, 0, len(nodes))
	for _, node := range nodes {
		labels := map[string]string{}
		if node.capacityType != "" {
			labels[capacityTypeLabel] = node.capacityType
		}
		nodeInfo := schedulerframework.NewNodeInfo()
		nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: node.name, Labels: labels}})
		score, status := plugin.Score(ctx, state, pod, nodeInfo)
		require.True(t, status.IsSuccess(), "score %s: %v", node.name, status)
		scores = append(scores, fwk.NodeScore{Name: node.name, Score: score})
	}

	require.NotNil(t, plugin.ScoreExtensions())
	status := plugin.ScoreExtensions().NormalizeScore(ctx, state, pod, scores)
	require.True(t, status.IsSuccess(), "normalize: %v", status)

	result := make(map[string]int64, len(scores))
	for _, score := range scores {
		assert.GreaterOrEqual(t, score.Score, fwk.MinScore, "score of %s is below the framework range", score.Name)
		assert.LessOrEqual(t, score.Score, fwk.MaxScore, "score of %s is above the framework range", score.Name)
		result[score.Name] = score.Score
	}
	return result
}

func newScorePlugin(cfg *config.GPUFitConfig) *GPUFit {
	logger := klog.Background()
	return &GPUFit{logger: &logger, ctx: context.Background(), cfg: cfg}
}

// The case the preference exists for: an on-demand node is nearly full and a
// reserved node is empty. Compact placement alone picks the on-demand node and
// leaves the reserved capacity idle.
func TestNormalizeScoreRanksEmptyReservedNodeAboveBusyOnDemandNode(t *testing.T) {
	pod := newIndexedWorkerPod("worker", "uid-worker", "")
	scores := scoreAndNormalize(t, newScorePlugin(nil), pod, []scoredNode{
		{name: "on-demand-busy", capacityType: "on-demand", placement: 95},
		{name: "reserved-empty", capacityType: "reserved", placement: 0},
		{name: "spot-busy", capacityType: "spot", placement: 100},
		{name: "unlabeled-busy", placement: 100},
	})

	for _, other := range []string{"on-demand-busy", "spot-busy", "unlabeled-busy"} {
		assert.Greater(t, scores["reserved-empty"], scores[other], "reserved node must outrank %s", other)
		// The gap has to survive the other score plugins, whose weights are
		// 1 to 3 against 5 for this plugin.
		assert.GreaterOrEqual(t, scores["reserved-empty"]-scores[other], int64(40), "gap to %s", other)
	}
}

func TestNormalizeScoreKeepsPlacementOrderWithinEachCapacityType(t *testing.T) {
	pod := newIndexedWorkerPod("worker", "uid-worker", "")
	scores := scoreAndNormalize(t, newScorePlugin(nil), pod, []scoredNode{
		{name: "reserved-full", capacityType: "reserved", placement: 90},
		{name: "reserved-half", capacityType: "reserved", placement: 50},
		{name: "reserved-empty", capacityType: "reserved", placement: 0},
		{name: "on-demand-full", capacityType: "on-demand", placement: 90},
		{name: "on-demand-half", capacityType: "on-demand", placement: 50},
		{name: "on-demand-empty", capacityType: "on-demand", placement: 0},
	})

	assert.Greater(t, scores["reserved-full"], scores["reserved-half"])
	assert.Greater(t, scores["reserved-half"], scores["reserved-empty"])
	assert.Greater(t, scores["on-demand-full"], scores["on-demand-half"])
	assert.Greater(t, scores["on-demand-half"], scores["on-demand-empty"])
	assert.Greater(t, scores["reserved-empty"], scores["on-demand-full"])
}

// A cluster that has no reserved node, or nothing but reserved nodes, must
// score exactly as before the preference existed.
func TestNormalizeScoreLeavesUniformClustersUntouched(t *testing.T) {
	pod := newIndexedWorkerPod("worker", "uid-worker", "")
	for name, capacityTypes := range map[string][]string{
		"no label":           {"", "", ""},
		"on-demand only":     {"on-demand", "on-demand", "on-demand"},
		"on-demand and spot": {"on-demand", "spot", ""},
		"reserved only":      {"reserved", "reserved", "reserved"},
	} {
		t.Run(name, func(t *testing.T) {
			scores := scoreAndNormalize(t, newScorePlugin(nil), pod, []scoredNode{
				{name: "a", capacityType: capacityTypes[0], placement: 100},
				{name: "b", capacityType: capacityTypes[1], placement: 37},
				{name: "c", capacityType: capacityTypes[2], placement: 0},
			})
			assert.Equal(t, map[string]int64{"a": 100, "b": 37, "c": 0}, scores)
		})
	}
}

func TestNormalizeScoreReadsTheLabelCaseInsensitively(t *testing.T) {
	pod := newIndexedWorkerPod("worker", "uid-worker", "")
	scores := scoreAndNormalize(t, newScorePlugin(nil), pod, []scoredNode{
		{name: "reserved", capacityType: " Reserved ", placement: 0},
		{name: "on-demand", capacityType: "on-demand", placement: 100},
	})
	assert.Greater(t, scores["reserved"], scores["on-demand"])
}

func TestNormalizeScoreCanBeDisabled(t *testing.T) {
	pod := newIndexedWorkerPod("worker", "uid-worker", "")
	plugin := newScorePlugin(&config.GPUFitConfig{PreferReservedCapacity: ptr.To(false)})
	scores := scoreAndNormalize(t, plugin, pod, []scoredNode{
		{name: "on-demand-busy", capacityType: "on-demand", placement: 95},
		{name: "reserved-empty", capacityType: "reserved", placement: 0},
	})
	assert.Equal(t, map[string]int64{"on-demand-busy": 95, "reserved-empty": 0}, scores)
}

// Score ranks a node last when another Pending pod holds this pod's index on
// it, so that the pod does not park in Permit. Reserved capacity must not lift
// such a node back above the nodes where the pod can start at once.
func TestNormalizeScoreKeepsIndexOccupiedReservedNodeLast(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	require.NoError(t, v1.AddToScheme(scheme))
	idxAlloc, err := indexallocator.NewIndexAllocator(ctx, fake.NewClientBuilder().WithScheme(scheme).Build())
	require.NoError(t, err)
	idxAlloc.SetReady()

	holder := newIndexedWorkerPod("holder", "uid-holder", "")
	require.True(t, idxAlloc.TryOccupyNodeIndex(holder, "reserved-index-taken", 1))

	plugin := newScorePlugin(nil)
	plugin.indexAllocator = idxAlloc
	pod := newIndexedWorkerPod("worker", "uid-worker", "")
	scores := scoreAndNormalize(t, plugin, pod, []scoredNode{
		{name: "reserved-index-taken", capacityType: "reserved", placement: 80},
		{name: "reserved-free", capacityType: "reserved", placement: 10},
		{name: "on-demand-free", capacityType: "on-demand", placement: 80},
	})

	assert.Equal(t, int64(0), scores["reserved-index-taken"])
	assert.Greater(t, scores["on-demand-free"], scores["reserved-index-taken"])
	assert.Greater(t, scores["reserved-free"], scores["on-demand-free"])
}

// When the only reserved node is one the pod cannot start on at once, the
// other nodes keep their placement scores in full: there is no reserved node
// to rank above them, and rescaling would only blur their order.
func TestNormalizeScoreIgnoresAnIndexOccupiedReservedNode(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	require.NoError(t, v1.AddToScheme(scheme))
	idxAlloc, err := indexallocator.NewIndexAllocator(ctx, fake.NewClientBuilder().WithScheme(scheme).Build())
	require.NoError(t, err)
	idxAlloc.SetReady()

	holder := newIndexedWorkerPod("holder", "uid-holder", "")
	require.True(t, idxAlloc.TryOccupyNodeIndex(holder, "reserved-index-taken", 1))

	plugin := newScorePlugin(nil)
	plugin.indexAllocator = idxAlloc
	pod := newIndexedWorkerPod("worker", "uid-worker", "")
	scores := scoreAndNormalize(t, plugin, pod, []scoredNode{
		{name: "reserved-index-taken", capacityType: "reserved", placement: 80},
		{name: "on-demand-a", capacityType: "on-demand", placement: 95},
		{name: "on-demand-b", capacityType: "on-demand", placement: 91},
	})

	assert.Equal(t, int64(0), scores["reserved-index-taken"])
	assert.Equal(t, int64(95), scores["on-demand-a"])
	assert.Equal(t, int64(91), scores["on-demand-b"])
}

// Pods that are not TensorFusion workers get 0 from Score for every node and
// must not be touched: other plugins alone decide where they go.
func TestNormalizeScoreIgnoresOtherPods(t *testing.T) {
	ctx := context.Background()
	plugin := newScorePlugin(nil)
	pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "plain", Namespace: "default"}}
	state := schedulerframework.NewCycleState()

	scores := fwk.NodeScoreList{{Name: "reserved", Score: 0}, {Name: "on-demand", Score: 0}}
	for _, name := range []string{"reserved", "on-demand"} {
		nodeInfo := schedulerframework.NewNodeInfo()
		nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: name, Labels: map[string]string{capacityTypeLabel: name}}})
		score, status := plugin.Score(ctx, state, pod, nodeInfo)
		require.True(t, status.IsSuccess())
		require.Zero(t, score)
	}
	status := plugin.NormalizeScore(ctx, state, pod, scores)
	require.True(t, status.IsSuccess())
	assert.Equal(t, fwk.NodeScoreList{{Name: "reserved", Score: 0}, {Name: "on-demand", Score: 0}}, scores)
}

func TestGPUFitConfigPreferReservedCapacityDefault(t *testing.T) {
	var nilConfig *config.GPUFitConfig
	assert.True(t, nilConfig.GetPreferReservedCapacity())
	assert.True(t, (&config.GPUFitConfig{}).GetPreferReservedCapacity())
	assert.False(t, (&config.GPUFitConfig{PreferReservedCapacity: ptr.To(false)}).GetPreferReservedCapacity())
	assert.True(t, (&config.GPUFitConfig{PreferReservedCapacity: ptr.To(true)}).GetPreferReservedCapacity())
}
