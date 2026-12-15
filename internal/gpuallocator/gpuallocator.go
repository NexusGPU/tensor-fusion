// Package gpuallocator handles GPU allocation
package gpuallocator

import (
	"context"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	goerrors "github.com/pkg/errors"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/config"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator/filter"
	"github.com/NexusGPU/tensor-fusion/internal/indexallocator"
	"github.com/NexusGPU/tensor-fusion/internal/metrics"
	"github.com/NexusGPU/tensor-fusion/internal/quota"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/samber/lo"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/events"
	"k8s.io/client-go/util/retry"
	fwk "k8s.io/kube-scheduler/framework"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/manager"
)

const MaxGPUCounterPerAllocation = 128
const CleanUpCheckInterval = 3 * time.Minute

// DefaultAssumedAllocationTTL bounds how long an assumed (uncommitted) GPU
// reservation can survive in memory. Must exceed the longest expected gang
// Permit wait so pods waiting for peers are not expired mid-cycle. A pod that
// stays "assumed" longer than this is treated as orphaned (e.g. operator
// crashed between Reserve and PreBind) and reclaimed by reconcileAllocationState.
const DefaultAssumedAllocationTTL = 30 * time.Minute

var mu sync.Mutex
var GPUCapacityMap = map[string]tfv1.Resource{}

func GetGPUCapacity(model string) (tfv1.Resource, bool) {
	mu.Lock()
	defer mu.Unlock()
	resource, found := GPUCapacityMap[model]
	return resource, found
}

// partitionConfig is an immutable snapshot of all 5 partition-related
// config maps. The writer (LoadPartitionTemplatesFromConfig) constructs a
// fresh *partitionConfig and publishes it atomically; readers do a single
// atomic Load and then read freely from the snapshot.
//
// The contract is structural: once a *partitionConfig is published via
// partitionConfigPtr.Store, NONE of its fields are mutated. Any
// "modification" goes through publishing a brand-new snapshot. This makes
// "post-publish immutability" a property of the type, not a comment.
type partitionConfig struct {
	// Templates: GPU model -> templateID -> template info.
	Templates map[string]map[string]config.PartitionTemplateInfo
	// MaxPartitions: GPU model -> max partitions (e.g. 7 for MIG).
	MaxPartitions map[string]uint32
	// MaxPlacementSlots: GPU model -> max placement slots (e.g. 8 for MIG).
	MaxPlacementSlots map[string]uint32
	// MaxIsolationGroups: GPU model -> max isolation groups (e.g. 4 for Ascend vGroups).
	MaxIsolationGroups map[string]uint32
	// TotalExtendedResources: GPU model -> resource name -> total capacity.
	// For Ascend NPU: {"AICORE": 8, "AICPU": 7, "VPC": 12, ...}.
	TotalExtendedResources map[string]map[string]uint32
}

func newEmptyPartitionConfig() *partitionConfig {
	return &partitionConfig{
		Templates:              map[string]map[string]config.PartitionTemplateInfo{},
		MaxPartitions:          map[string]uint32{},
		MaxPlacementSlots:      map[string]uint32{},
		MaxIsolationGroups:     map[string]uint32{},
		TotalExtendedResources: map[string]map[string]uint32{},
	}
}

// clone shallow-copies the outer maps so test helpers can mutate the result
// without disturbing the currently-published snapshot. Inner maps are
// reference-shared and remain immutable.
func (c *partitionConfig) clone() *partitionConfig {
	next := &partitionConfig{
		Templates:              make(map[string]map[string]config.PartitionTemplateInfo, len(c.Templates)),
		MaxPartitions:          make(map[string]uint32, len(c.MaxPartitions)),
		MaxPlacementSlots:      make(map[string]uint32, len(c.MaxPlacementSlots)),
		MaxIsolationGroups:     make(map[string]uint32, len(c.MaxIsolationGroups)),
		TotalExtendedResources: make(map[string]map[string]uint32, len(c.TotalExtendedResources)),
	}
	for k, v := range c.Templates {
		next.Templates[k] = v
	}
	for k, v := range c.MaxPartitions {
		next.MaxPartitions[k] = v
	}
	for k, v := range c.MaxPlacementSlots {
		next.MaxPlacementSlots[k] = v
	}
	for k, v := range c.MaxIsolationGroups {
		next.MaxIsolationGroups[k] = v
	}
	for k, v := range c.TotalExtendedResources {
		next.TotalExtendedResources[k] = v
	}
	return next
}

// partitionConfigPtr holds the current snapshot. Read with .Load(); replace
// with .Store(newCfg). NEVER mutate a value returned from .Load().
var partitionConfigPtr atomic.Pointer[partitionConfig]

func init() {
	// Seed with an empty snapshot so readers never observe nil between
	// process start and the first LoadPartitionTemplatesFromConfig.
	partitionConfigPtr.Store(newEmptyPartitionConfig())
}

// GetPartitionTemplates returns the templates map for a GPU model from the
// current snapshot. The returned inner map is post-publish-immutable, so
// callers may iterate / read it without holding any lock.
func GetPartitionTemplates(gpuModel string) (map[string]config.PartitionTemplateInfo, bool) {
	templates, ok := partitionConfigPtr.Load().Templates[gpuModel]
	return templates, ok
}

// GetMaxPartitions returns MaxPartitions for a model from the current
// snapshot, or 0 if missing.
func GetMaxPartitions(gpuModel string) uint32 {
	return partitionConfigPtr.Load().MaxPartitions[gpuModel]
}

// GetMaxPlacementSlots returns MaxPlacementSlots for a model from the current
// snapshot.
func GetMaxPlacementSlots(gpuModel string) (uint32, bool) {
	v, ok := partitionConfigPtr.Load().MaxPlacementSlots[gpuModel]
	return v, ok
}

// GetMaxIsolationGroups returns MaxIsolationGroups for a model from the
// current snapshot.
func GetMaxIsolationGroups(gpuModel string) (uint32, bool) {
	v, ok := partitionConfigPtr.Load().MaxIsolationGroups[gpuModel]
	return v, ok
}

// GetTotalExtendedResources returns the extended-resources map for a GPU
// model from the current snapshot.
func GetTotalExtendedResources(gpuModel string) (map[string]uint32, bool) {
	v, ok := partitionConfigPtr.Load().TotalExtendedResources[gpuModel]
	return v, ok
}

// GetPartitionConfigSnapshot returns the MaxPartitions and PartitionTemplate
// maps from the current snapshot as a single atomic pair. Used by callers
// that hand both maps to a filter / strategy and need them cross-consistent.
// Both maps are post-publish-immutable, so the snapshot is safe to use long
// after the call returns.
func GetPartitionConfigSnapshot() (map[string]uint32, map[string]map[string]config.PartitionTemplateInfo) {
	cfg := partitionConfigPtr.Load()
	return cfg.MaxPartitions, cfg.Templates
}

// MutatePartitionConfigForTesting clones the current snapshot, applies fn to
// the clone, then atomically publishes the result. Test-only — production
// code MUST go through LoadPartitionTemplatesFromConfig so the contract of
// "writer constructs a whole new snapshot" is enforced.
func MutatePartitionConfigForTesting(fn func(*partitionConfig)) {
	old := partitionConfigPtr.Load()
	next := old.clone()
	fn(next)
	partitionConfigPtr.Store(next)
}

// LoadPartitionTemplatesFromConfig builds a fresh *partitionConfig from the
// supplied GPU info list and atomically publishes it. Called from
// providerconfig_controller and pricing reload paths; concurrent readers
// observe either the previous or the new snapshot, never a torn state.
func LoadPartitionTemplatesFromConfig(gpuInfos []config.GpuInfo) {
	cfg := &partitionConfig{
		Templates:              make(map[string]map[string]config.PartitionTemplateInfo, len(gpuInfos)*2),
		MaxPartitions:          make(map[string]uint32, len(gpuInfos)*2),
		MaxPlacementSlots:      make(map[string]uint32, len(gpuInfos)*2),
		MaxIsolationGroups:     make(map[string]uint32, len(gpuInfos)*2),
		TotalExtendedResources: make(map[string]map[string]uint32, len(gpuInfos)*2),
	}

	for _, gpuInfo := range gpuInfos {
		// Store max partitions
		if gpuInfo.MaxPartitions > 0 {
			cfg.MaxPartitions[gpuInfo.Model] = gpuInfo.MaxPartitions
			cfg.MaxPartitions[gpuInfo.FullModelName] = gpuInfo.MaxPartitions
		}

		// Store max placement slots
		if gpuInfo.MaxPlacementSlots > 0 {
			cfg.MaxPlacementSlots[gpuInfo.Model] = gpuInfo.MaxPlacementSlots
			cfg.MaxPlacementSlots[gpuInfo.FullModelName] = gpuInfo.MaxPlacementSlots
		}

		// Store max isolation groups (for Ascend vGroups)
		if gpuInfo.MaxIsolationGroups > 0 {
			cfg.MaxIsolationGroups[gpuInfo.Model] = gpuInfo.MaxIsolationGroups
			cfg.MaxIsolationGroups[gpuInfo.FullModelName] = gpuInfo.MaxIsolationGroups
		}

		// Store total extended resources (for Ascend AICORE, AICPU, etc.)
		if len(gpuInfo.TotalExtendedResources) > 0 {
			cfg.TotalExtendedResources[gpuInfo.Model] = gpuInfo.TotalExtendedResources
			cfg.TotalExtendedResources[gpuInfo.FullModelName] = gpuInfo.TotalExtendedResources
		}

		// Store partition templates
		if len(gpuInfo.PartitionTemplates) > 0 {
			templateMap := make(map[string]config.PartitionTemplateInfo, len(gpuInfo.PartitionTemplates))
			for _, template := range gpuInfo.PartitionTemplates {
				templateMap[template.TemplateID] = template
				// Also index by Name for convenience (e.g., "vir01")
				if template.Name != "" && template.Name != template.TemplateID {
					templateMap[template.Name] = template
				}
			}
			cfg.Templates[gpuInfo.Model] = templateMap
			cfg.Templates[gpuInfo.FullModelName] = templateMap
		}
	}

	partitionConfigPtr.Store(cfg)
}

type Strategy interface {
	// When isForNode = true, indicates each GPU's node level score
	// otherwise it's single GPU score inside one node
	Score(gpu *tfv1.GPU, isForNode bool) int

	SelectGPUs(gpus []*tfv1.GPU, count uint) ([]*tfv1.GPU, error)
}

// When called /api/simulate-schedule with Pod yaml as body, return detailed filter details
type SimulateSchedulingFilterDetail struct {
	FilterStageDetails []filter.FilterDetail
}

func (p *SimulateSchedulingFilterDetail) Clone() fwk.StateData {
	if p == nil {
		return nil
	}
	clone := &SimulateSchedulingFilterDetail{
		FilterStageDetails: make([]filter.FilterDetail, len(p.FilterStageDetails)),
	}
	for i, detail := range p.FilterStageDetails {
		clone.FilterStageDetails[i] = detail
		clone.FilterStageDetails[i].Before = append([]string(nil), detail.Before...)
		clone.FilterStageDetails[i].After = append([]string(nil), detail.After...)
	}
	return clone
}

// NewStrategy creates a strategy based on the placement mode
func NewStrategy(placementMode tfv1.PlacementMode, cfg *config.GPUFitConfig, nodeGpuStore map[string]map[string]*tfv1.GPU) Strategy {
	switch placementMode {
	case tfv1.PlacementModeLowLoadFirst:
		return LowLoadFirst{cfg: cfg, nodeGpuStore: nodeGpuStore}
	case tfv1.PlacementModeCompactFirst:
		return CompactFirst{cfg: cfg, nodeGpuStore: nodeGpuStore}
	default:
		return NodeCompactGPULowLoad{cfg: cfg, nodeGpuStore: nodeGpuStore}
	}
}

type GpuAllocator struct {
	client.Client
	filterRegistry *filter.FilterRegistry
	quotaStore     *quota.QuotaStore

	// In-memory store of GPUs
	gpuStore        map[types.NamespacedName]*tfv1.GPU
	nodeGpuStore    map[string]map[string]*tfv1.GPU
	poolGpuStore    map[string]map[string]*tfv1.GPU
	nodeWorkerStore map[string]map[types.NamespacedName]struct{}
	storeMutex      sync.RWMutex
	allocateMutex   sync.Mutex // serializes Alloc() callers that do CheckQuotaAndFilter + Bind in one step (tests, single-shot paths outside the scheduler plugin)
	syncInterval    time.Duration
	cancel          context.CancelFunc
	ctx             context.Context
	// isolationPolicy is the scheduler-wide policy. Static is the compatible
	// default; Dynamic is enabled by the operator command line.
	isolationPolicy tfv1.IsolationModePolicyType

	// Queue for tracking modified GPUs that need to be synced
	dirtyQueue     map[types.NamespacedName]struct{}
	dirtyQueueLock sync.Mutex

	// overcommittedGPUs holds the GPUs whose committed allocations exceed
	// their capacity, as of the last status sync. It exists only so that
	// entering and leaving that state is reported once instead of on every
	// sync; placement decisions never read it.
	overcommittedGPUs    map[types.NamespacedName]struct{}
	overcommittedGPULock sync.Mutex
	// overcommitReports limits how often those changes are logged and recorded
	// as Events; same lock.
	overcommitReports overcommitReportLimiter
	// eventRecorder is optional; without it over-commit is reported in the
	// log only.
	eventRecorder events.EventRecorder

	// each pod can only allocate and deallocate once, and deallocation must be after allocation
	uniqueAllocation       map[string]*tfv1.AllocRequest
	assumedAllocation      map[string]*tfv1.AllocRequest
	uniqueDeallocation     map[string]struct{}
	podNamespaceNsToPodUID map[string]string

	// assumedAllocationTimestamps records when each assumed entry was created so
	// reconcileAllocationState can sweep stale ones whose pod never reached
	// PreBind (e.g. operator crash between Reserve and PreBind). Keyed by podUID
	// in lockstep with assumedAllocation. Always mutated under storeMutex.
	assumedAllocationTimestamps map[string]time.Time
	// assumedAllocationTTL bounds how long an assumed (uncommitted) reservation
	// can survive. Must exceed the maximum expected gang Permit wait so pods
	// waiting for peers are not expired mid-cycle. Sweep happens during
	// reconcileAllocationState.
	assumedAllocationTTL time.Duration

	maxWorkerPerNode int

	// ignoreReservedCapacity is the inverse of the scheduler plugin's
	// preferReservedCapacity, so that the zero value is the default.
	ignoreReservedCapacity atomic.Bool

	initGPUStoreOnce    sync.Once
	reconcileWorkerOnce sync.Once
	initializedCh       chan struct{}

	bindHandlers   []func(req *tfv1.AllocRequest)
	indexAllocator *indexallocator.IndexAllocator

	// gangWaitingProbe, when set, lets the assumed-allocation TTL sweep
	// recognize pods that are legitimately parked at Permit (gang waiting).
	// Returning true tells the sweep to leave the entry alone and refresh its
	// timestamp. Wired from cmd/main.go to avoid a gang→allocator package
	// dependency. nil → no gang awareness (treat every entry uniformly).
	gangWaitingProbe func(podUID string) bool
}

// SetIsolationPolicy configures the scheduler-wide isolation policy. The
// policy is intentionally global in the first implementation; GPUPool-level
// policy selection is reserved for a future API extension.
func (s *GpuAllocator) SetIsolationPolicy(policy tfv1.IsolationModePolicyType) {
	if policy != tfv1.IsolationModePolicyDynamic {
		policy = tfv1.IsolationModePolicyStatic
	}
	s.storeMutex.Lock()
	s.isolationPolicy = policy
	s.storeMutex.Unlock()
}

func (s *GpuAllocator) IsolationPolicy() tfv1.IsolationModePolicyType {
	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()
	if s.isolationPolicy == "" {
		return tfv1.IsolationModePolicyStatic
	}
	return s.isolationPolicy
}

func NewGpuAllocator(
	ctx context.Context,
	indexAllocator *indexallocator.IndexAllocator,
	client client.Client,
	syncInterval time.Duration,
) *GpuAllocator {
	log := log.FromContext(ctx)

	if client == nil {
		log.Error(fmt.Errorf("client cannot be nil"), "Failed to create GPU allocator")
		return nil
	}

	// Create base filter store with common filters
	baseRegistry := filter.NewFilterRegistry().With(
		filter.NewPhaseFilter(tfv1.TensorFusionGPUPhaseRunning),
	)

	// Create quota store
	quotaStore := quota.NewQuotaStore(client, ctx)

	if indexAllocator == nil {
		newIndexAllocator, err := indexallocator.NewIndexAllocator(ctx, client)
		if err != nil {
			log.Error(err, "Failed to create index allocator")
			return nil
		}
		indexAllocator = newIndexAllocator
	}

	allocator := &GpuAllocator{
		Client:          client,
		filterRegistry:  baseRegistry,
		quotaStore:      quotaStore,
		gpuStore:        make(map[types.NamespacedName]*tfv1.GPU),
		nodeGpuStore:    make(map[string]map[string]*tfv1.GPU),
		poolGpuStore:    make(map[string]map[string]*tfv1.GPU),
		nodeWorkerStore: make(map[string]map[types.NamespacedName]struct{}),
		syncInterval:    syncInterval,
		dirtyQueue:      make(map[types.NamespacedName]struct{}),
		ctx:             ctx,

		indexAllocator:              indexAllocator,
		uniqueAllocation:            make(map[string]*tfv1.AllocRequest, 512),
		assumedAllocation:           make(map[string]*tfv1.AllocRequest, 512),
		assumedAllocationTimestamps: make(map[string]time.Time, 512),
		assumedAllocationTTL:        DefaultAssumedAllocationTTL,
		uniqueDeallocation:          make(map[string]struct{}, 512),
		podNamespaceNsToPodUID:      make(map[string]string, 512),
		initializedCh:               make(chan struct{}),
	}

	return allocator
}

// SetEventRecorder sets the recorder used for GPU events raised by the
// allocator. SetupWithManager installs the manager's recorder when none is set.
func (s *GpuAllocator) SetEventRecorder(recorder events.EventRecorder) {
	s.eventRecorder = recorder
}

func (s *GpuAllocator) RegisterBindHandler(handler func(req *tfv1.AllocRequest)) {
	s.bindHandlers = append(s.bindHandlers, handler)
}

// SetGangWaitingProbe wires a predicate that reports whether a pod is in the
// gang Permit-wait state. The assumed-allocation TTL sweep uses this to avoid
// evicting legitimately-waiting gang members whose Permit can outlast the
// default TTL (gang default is IndefiniteGangWaitDuration ≈ 100 years).
func (s *GpuAllocator) SetGangWaitingProbe(probe func(podUID string) bool) {
	s.gangWaitingProbe = probe
}

func (s *GpuAllocator) UpsertGPUForTesting(ctx context.Context, gpu *tfv1.GPU) {
	s.handleGPUCreate(ctx, gpu)
}

func (s *GpuAllocator) GetAllocationInfo() (
	gpuStore map[types.NamespacedName]*tfv1.GPU,
	nodeWorkerStore map[string]map[types.NamespacedName]struct{},
	uniqueAllocation map[string]*tfv1.AllocRequest,
) {
	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()

	gpuStore = make(map[types.NamespacedName]*tfv1.GPU, len(s.gpuStore))
	for key, gpu := range s.gpuStore {
		if gpu == nil {
			continue
		}
		gpuCopy := gpu.DeepCopy()
		// This snapshot is for reporting (metrics, the allocation info
		// endpoint, pool statistics), so it carries the same figure as
		// status.available on the API server.
		gpuCopy.Status.Available = publishedGPUAvailable(gpuCopy.Status.Available)
		gpuStore[key] = gpuCopy
	}

	nodeWorkerStore = make(map[string]map[types.NamespacedName]struct{}, len(s.nodeWorkerStore))
	for nodeName, workers := range s.nodeWorkerStore {
		workerCopy := make(map[types.NamespacedName]struct{}, len(workers))
		for worker := range workers {
			workerCopy[worker] = struct{}{}
		}
		nodeWorkerStore[nodeName] = workerCopy
	}

	uniqueAllocation = cloneAllocRequestMap(s.uniqueAllocation)
	return gpuStore, nodeWorkerStore, uniqueAllocation
}

func cloneGPUMap(gpuMap map[string]*tfv1.GPU) map[string]*tfv1.GPU {
	innerCopy := make(map[string]*tfv1.GPU, len(gpuMap))
	for gpuName, gpu := range gpuMap {
		if gpu == nil {
			innerCopy[gpuName] = nil
			continue
		}
		innerCopy[gpuName] = gpu.DeepCopy()
	}
	return innerCopy
}

func cloneGPUSlice(gpus []*tfv1.GPU) []*tfv1.GPU {
	result := make([]*tfv1.GPU, len(gpus))
	for i, gpu := range gpus {
		if gpu == nil {
			continue
		}
		result[i] = gpu.DeepCopy()
	}
	return result
}

func cloneAllocRequestMap(requests map[string]*tfv1.AllocRequest) map[string]*tfv1.AllocRequest {
	result := make(map[string]*tfv1.AllocRequest, len(requests))
	for key, req := range requests {
		if req == nil {
			result[key] = nil
			continue
		}
		result[key] = req.DeepCopy()
	}
	return result
}

func (s *GpuAllocator) snapshotGPUStore() map[types.NamespacedName]*tfv1.GPU {
	result := make(map[types.NamespacedName]*tfv1.GPU, len(s.gpuStore))
	for key, gpu := range s.gpuStore {
		if gpu == nil {
			result[key] = nil
			continue
		}
		result[key] = gpu.DeepCopy()
	}
	return result
}

// GetNodeGpuStore returns a snapshot of the node-to-GPU map.
// The caller can safely iterate and inspect the returned GPUs without holding any lock.
func (s *GpuAllocator) GetNodeGpuStore() map[string]map[string]*tfv1.GPU {
	s.storeMutex.RLock()

	result := make(map[string]map[string]*tfv1.GPU, len(s.nodeGpuStore))
	for nodeName, gpuMap := range s.nodeGpuStore {
		result[nodeName] = cloneGPUMap(gpuMap)
	}
	assumedAllocations := cloneAllocRequestMap(s.assumedAllocation)
	s.storeMutex.RUnlock()

	if len(assumedAllocations) == 0 {
		return result
	}

	gpuIndex := make(map[string]*tfv1.GPU, len(result)*4)
	for _, gpuMap := range result {
		for gpuName, gpu := range gpuMap {
			gpuIndex[gpuName] = gpu
		}
	}
	s.applyAssumedAllocationsToGPUCopies(gpuIndex, assumedAllocations)
	return result
}

func (s *GpuAllocator) applyAssumedAllocationsToGPUCopies(gpuIndex map[string]*tfv1.GPU, assumedAllocations map[string]*tfv1.AllocRequest) {
	for podUID, req := range assumedAllocations {
		if req == nil {
			continue
		}
		for _, gpuName := range req.GPUNames {
			gpu := gpuIndex[gpuName]
			if gpu == nil {
				log.FromContext(s.ctx).V(4).Info("Skipping assumed allocation for missing GPU in snapshot", "podUID", podUID, "gpu", gpuName)
				continue
			}
			if err := s.applyAllocationToGPU(gpu, req, gpuName); err != nil {
				log.FromContext(s.ctx).Error(err, "Failed to apply assumed allocation to GPU snapshot", "podUID", podUID, "gpu", gpuName)
			}
			if gpu.Status.IsolationPolicy == tfv1.IsolationModePolicyDynamic && gpu.Status.ActiveIsolationMode == "" && req.Isolation != tfv1.IsolationModePartitioned {
				gpu.Status.ActiveIsolationMode = req.Isolation
			}
		}
	}
}

func (s *GpuAllocator) nodeNameForAllocationLocked(req *tfv1.AllocRequest) string {
	if req == nil || len(req.GPUNames) == 0 {
		return ""
	}
	gpu := s.gpuStore[types.NamespacedName{Name: req.GPUNames[0]}]
	if gpu == nil {
		return ""
	}
	return gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
}

func (s *GpuAllocator) effectiveNodeWorkerCountsLocked() map[string]int {
	counts := make(map[string]int, len(s.nodeWorkerStore)+len(s.assumedAllocation))
	for nodeName, workers := range s.nodeWorkerStore {
		counts[nodeName] = len(workers)
	}
	for _, req := range s.assumedAllocation {
		nodeName := s.nodeNameForAllocationLocked(req)
		if nodeName == "" {
			continue
		}
		counts[nodeName]++
	}
	return counts
}

// GetNodeWorkerStoreSnapshot returns a copied node-to-worker map. Used by
// defrag to iterate the workers on a candidate node without holding the
// allocator lock.
func (s *GpuAllocator) GetNodeWorkerStoreSnapshot() map[string]map[types.NamespacedName]struct{} {
	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()
	result := make(map[string]map[types.NamespacedName]struct{}, len(s.nodeWorkerStore))
	for nodeName, workerMap := range s.nodeWorkerStore {
		innerCopy := make(map[types.NamespacedName]struct{}, len(workerMap))
		for k, v := range workerMap {
			innerCopy[k] = v
		}
		result[nodeName] = innerCopy
	}
	return result
}

// WaitUntilReady blocks until the allocator has finished its initial load
// or ctx is cancelled. Returns true if initialization completed.
func (s *GpuAllocator) WaitUntilReady(ctx context.Context) bool {
	if s == nil || s.initializedCh == nil {
		return false
	}
	select {
	case <-s.initializedCh:
		return true
	case <-ctx.Done():
		return false
	}
}

// IsReady reports whether the allocator has finished its initial load.
func (s *GpuAllocator) IsReady() bool {
	if s == nil || s.initializedCh == nil {
		return false
	}
	select {
	case <-s.initializedCh:
		return true
	default:
		return false
	}
}

// MaxWorkerPerNode exposes the cap used by CheckQuotaAndFilter so defrag
// can size its joint placement simulation slot count.
func (s *GpuAllocator) MaxWorkerPerNode() int {
	return s.maxWorkerPerNode
}

// AllocRequest encapsulates all parameters needed for GPU allocation
func (s *GpuAllocator) SetMaxWorkerPerNode(maxWorkerPerNode int) {
	s.maxWorkerPerNode = maxWorkerPerNode
}

// PreferReservedCapacity reports whether the scheduler ranks nodes on reserved
// capacity above the others (the plugin's preferReservedCapacity, on unless
// configured otherwise). Defrag reads it so that it only plans moves the
// scheduler will carry out.
func (s *GpuAllocator) PreferReservedCapacity() bool {
	return !s.ignoreReservedCapacity.Load()
}

// SetPreferReservedCapacity is called by the scheduler plugin with its
// configuration.
func (s *GpuAllocator) SetPreferReservedCapacity(prefer bool) {
	s.ignoreReservedCapacity.Store(!prefer)
}

var ScalingQuotaExceededError = goerrors.New("scaling quota exceeded")

func IsScalingQuotaExceededError(err error) bool {
	return goerrors.Is(err, ScalingQuotaExceededError)
}

// Filter applies filters to a pool of GPUs based on the provided request and returns selected GPUs.
// It does not modify the GPU resources, only filters and selects them.
func (s *GpuAllocator) Filter(
	req *tfv1.AllocRequest,
	toFilterGPUs []*tfv1.GPU,
	isSimulateSchedule bool,
) ([]*tfv1.GPU, []filter.FilterDetail, error) {
	if s.IsolationPolicy() == tfv1.IsolationModePolicyDynamic && req.Isolation == tfv1.IsolationModePartitioned {
		return nil, nil, fmt.Errorf("dynamic policy does not support partitioned allocation")
	}
	toFilterGPUs = filterGPUsForIsolationPolicy(toFilterGPUs, s.IsolationPolicy(), req.Isolation)
	// Filter order: index -> isolation -> partition -> resource -> (model, vendor, nodeAffinity) -> sameNode
	filterRegistry := s.filterRegistry

	// 1. GPU index filter (extracted from resource filter)
	if len(req.GPUIndices) > 0 {
		filterRegistry = filterRegistry.With(filter.NewGPUIndexFilter(req.GPUIndices))
	}

	// 2. GPU isolation mode filter
	if req.Isolation != "" {
		filterRegistry = filterRegistry.With(filter.NewGPUIsolationModeFilter(req.Isolation))
	}
	if req.Isolation == tfv1.IsolationModeShared {
		filterRegistry = filterRegistry.With(filter.NewSharedWholeGPUFilter())
	}

	// 3. Partition template filter (only for partitioned mode)
	if req.Isolation == tfv1.IsolationModePartitioned {
		maxPartitionsSnap, partitionTemplateSnap := GetPartitionConfigSnapshot()
		filterRegistry = filterRegistry.With(filter.NewPartitionTemplateFilter(req.Isolation, req.PartitionTemplateID, maxPartitionsSnap, partitionTemplateSnap))
	}

	// 4. Resource filter (moved after isolation/partition filters)
	filterRegistry = filterRegistry.With(filter.NewResourceFilter(req.Request))

	// 5. GPU model filter if specified
	if req.GPUModel != "" {
		filterRegistry = filterRegistry.With(filter.NewGPUModelFilter(req.GPUModel))
	}

	// 6. GPU vendor filter if specified
	if req.GPUVendor != "" {
		filterRegistry = filterRegistry.With(filter.NewGPUVendorFilter(req.GPUVendor))
	}

	// 7. NOTE: deprecated, use Kubernetes native spec template affinity way
	if req.NodeAffinity != nil {
		filterRegistry = filterRegistry.With(filter.NewNodeAffinityFilter(s.Client, req.NodeAffinity))
	}

	// 8. Same node filter must be applied at final step
	if req.Count > 1 {
		filterRegistry = filterRegistry.With(filter.NewSameNodeFilter(req.Count))
	}

	// Apply the filters in sequence
	filteredGPUs, filterDetails, err := filterRegistry.Apply(s.ctx, req.WorkloadNameNamespace, toFilterGPUs, isSimulateSchedule)
	if err != nil {
		return nil, nil, fmt.Errorf("apply filters: %w", err)
	}

	return filteredGPUs, filterDetails, nil
}

func filterGPUsForIsolationPolicy(
	gpus []*tfv1.GPU,
	expectedPolicy tfv1.IsolationModePolicyType,
	requested tfv1.IsolationModeType,
) []*tfv1.GPU {
	filtered := make([]*tfv1.GPU, 0, len(gpus))
	for _, gpu := range gpus {
		if isGPUIsolationCompatible(expectedPolicy, gpu, requested) {
			filtered = append(filtered, gpu)
		}
	}
	return filtered
}

func isGPUIsolationCompatible(
	expectedPolicy tfv1.IsolationModePolicyType,
	gpu *tfv1.GPU,
	requested tfv1.IsolationModeType,
) bool {
	if gpu == nil {
		return false
	}
	if expectedPolicy == tfv1.IsolationModePolicyDynamic {
		if gpu.Status.IsolationPolicy != tfv1.IsolationModePolicyDynamic || gpu.Status.DynamicIsolationConflict {
			return false
		}
		return gpu.Status.ActiveIsolationMode == "" || gpu.Status.ActiveIsolationMode == requested
	}
	if gpu.Status.IsolationPolicy != "" && gpu.Status.IsolationPolicy != tfv1.IsolationModePolicyStatic {
		return false
	}
	if requested == "" || requested == tfv1.IsolationModeShared {
		return true
	}
	return gpu.Status.IsolationMode == "" || gpu.Status.IsolationMode == requested
}

// IsGPUIsolationCompatible reports whether a GPU may participate in placement
// and scoring for the scheduler-wide policy and requested isolation mode.
func (s *GpuAllocator) IsGPUIsolationCompatible(gpu *tfv1.GPU, requested tfv1.IsolationModeType) bool {
	return isGPUIsolationCompatible(s.IsolationPolicy(), gpu, requested)
}

func (s *GpuAllocator) FilterWithPreempt(
	req *tfv1.AllocRequest,
	preemptAllocRequests []*tfv1.AllocRequest,
	targetNodeNames ...string,
) ([]*tfv1.GPU, []filter.FilterDetail, error) {
	if s.IsolationPolicy() == tfv1.IsolationModePolicyDynamic && req.Isolation == tfv1.IsolationModePartitioned {
		return nil, nil, fmt.Errorf("dynamic policy does not support partitioned allocation")
	}
	gpuStore, nodeGpuStore := s.snapshotStoresForPreempt()
	toFilterGPUs, err := s.buildPreemptFilterInput(gpuStore, nodeGpuStore, preemptAllocRequests, targetNodeNames)
	if err != nil {
		return nil, nil, err
	}
	toFilterGPUs = filterGPUsForIsolationPolicy(toFilterGPUs, s.IsolationPolicy(), req.Isolation)

	filterRegistry := s.buildPreemptFilterRegistry(req)
	filteredGPUs, filterDetails, err := filterRegistry.Apply(s.ctx, req.WorkloadNameNamespace, toFilterGPUs, false)
	if err != nil {
		return nil, nil, fmt.Errorf("apply filters: %w", err)
	}

	log.FromContext(s.ctx).V(4).Info("[PREEMPT-DBG] FilterWithPreempt: filter results",
		"filteredGPUsCount", len(filteredGPUs),
		"toFilterGPUsCount", len(toFilterGPUs),
		"filterDetailsCount", len(filterDetails))
	return filteredGPUs, filterDetails, nil
}

func (s *GpuAllocator) snapshotStoresForPreempt() (map[types.NamespacedName]*tfv1.GPU, map[string]map[string]*tfv1.GPU) {
	s.storeMutex.RLock()
	gpuStore := s.snapshotGPUStore()
	nodeGpuStore := make(map[string]map[string]*tfv1.GPU, len(s.nodeGpuStore))
	for nodeName, gpuMap := range s.nodeGpuStore {
		nodeGpuStore[nodeName] = cloneGPUMap(gpuMap)
	}
	assumedAllocations := cloneAllocRequestMap(s.assumedAllocation)
	s.storeMutex.RUnlock()

	if len(assumedAllocations) == 0 {
		return gpuStore, nodeGpuStore
	}

	gpuIndex := make(map[string]*tfv1.GPU, len(gpuStore))
	for key, gpu := range gpuStore {
		if gpu == nil {
			continue
		}
		gpuIndex[key.Name] = gpu
	}
	s.applyAssumedAllocationsToGPUCopies(gpuIndex, assumedAllocations)

	nodeGPUIndex := make(map[string]*tfv1.GPU, len(gpuStore))
	for _, gpuMap := range nodeGpuStore {
		for gpuName, gpu := range gpuMap {
			nodeGPUIndex[gpuName] = gpu
		}
	}
	s.applyAssumedAllocationsToGPUCopies(nodeGPUIndex, assumedAllocations)
	return gpuStore, nodeGpuStore
}

func (s *GpuAllocator) buildPreemptFilterInput(
	gpuStore map[types.NamespacedName]*tfv1.GPU,
	nodeGpuStore map[string]map[string]*tfv1.GPU,
	preemptAllocRequests []*tfv1.AllocRequest,
	targetNodeNames []string,
) ([]*tfv1.GPU, error) {
	affectedNodes := make(map[string]bool)
	includedGPUs := make(map[string]bool)
	for _, nodeName := range targetNodeNames {
		affectedNodes[nodeName] = true
	}

	gpuReleasedMap, err := s.simulatePreemptedGPUReleases(gpuStore, preemptAllocRequests, len(targetNodeNames) == 0, affectedNodes, includedGPUs)
	if err != nil {
		return nil, err
	}

	toFilterGPUs := make([]*tfv1.GPU, 0, len(gpuReleasedMap))
	for _, gpuCopy := range gpuReleasedMap {
		toFilterGPUs = append(toFilterGPUs, gpuCopy)
	}
	if len(affectedNodes) == 0 {
		return nil, fmt.Errorf("FilterWithPreempt called with no affected nodes, invalid usage")
	}

	s.addAffectedNodeGPUs(nodeGpuStore, affectedNodes, includedGPUs, &toFilterGPUs, len(gpuReleasedMap))
	return toFilterGPUs, nil
}

func (s *GpuAllocator) simulatePreemptedGPUReleases(
	gpuStore map[types.NamespacedName]*tfv1.GPU,
	preemptAllocRequests []*tfv1.AllocRequest,
	trackAffectedNodes bool,
	affectedNodes map[string]bool,
	includedGPUs map[string]bool,
) (map[string]*tfv1.GPU, error) {
	gpuReleasedMap := make(map[string]*tfv1.GPU)

	log.FromContext(s.ctx).V(4).Info("[PREEMPT-DBG] FilterWithPreempt: starting to simulate release",
		"preemptAllocRequestsCount", len(preemptAllocRequests))

	for i, preemptAllocRequest := range preemptAllocRequests {
		log.FromContext(s.ctx).V(4).Info("[PREEMPT] Processing victim allocation",
			"victimIndex", i,
			"workload", preemptAllocRequest.WorkloadNameNamespace.Name,
			"gpuCount", preemptAllocRequest.Count,
			"gpuNames", preemptAllocRequest.GPUNames,
			"requestTflops", preemptAllocRequest.Request.Tflops.String(),
			"requestComputePercent", preemptAllocRequest.Request.ComputePercent.String(),
			"requestVram", preemptAllocRequest.Request.Vram.String())

		for _, gpuName := range preemptAllocRequest.GPUNames {
			gpuCopy, err := s.getOrCreateReleasedGPUCopy(gpuStore, gpuReleasedMap, includedGPUs, gpuName)
			if err != nil {
				return nil, err
			}
			if err := s.releaseVictimAllocationFromGPU(gpuCopy, preemptAllocRequest, gpuName); err != nil {
				return nil, err
			}
			if trackAffectedNodes {
				nodeName := gpuCopy.Status.NodeSelector[constants.KubernetesHostNameLabel]
				if nodeName != "" {
					affectedNodes[nodeName] = true
				}
			}
		}
	}

	return gpuReleasedMap, nil
}

func (s *GpuAllocator) getOrCreateReleasedGPUCopy(
	gpuStore map[types.NamespacedName]*tfv1.GPU,
	gpuReleasedMap map[string]*tfv1.GPU,
	includedGPUs map[string]bool,
	gpuName string,
) (*tfv1.GPU, error) {
	if gpuCopy, exists := gpuReleasedMap[gpuName]; exists {
		return gpuCopy, nil
	}

	gpu := gpuStore[types.NamespacedName{Name: gpuName}]
	if gpu == nil {
		return nil, fmt.Errorf("gpu %s not found", gpuName)
	}

	gpuCopy := gpu.DeepCopy()
	gpuReleasedMap[gpuName] = gpuCopy
	includedGPUs[gpuCopy.Name] = true
	return gpuCopy, nil
}

func (s *GpuAllocator) releaseVictimAllocationFromGPU(gpuCopy *tfv1.GPU, preemptAllocRequest *tfv1.AllocRequest, gpuName string) error {
	if gpuCopy == nil || preemptAllocRequest == nil {
		return fmt.Errorf("cannot simulate release on GPU %s: GPU and allocation request are required", gpuName)
	}
	if gpuCopy.Status.Capacity == nil || gpuCopy.Status.Available == nil {
		return fmt.Errorf("cannot simulate release on GPU %s: capacity or available resources are nil", gpuName)
	}

	beforeTflops := gpuCopy.Status.Available.Tflops.String()
	beforeVram := gpuCopy.Status.Available.Vram.String()

	reqTflops, err := s.requestedTflopsForGPU(gpuCopy, preemptAllocRequest.Request)
	if err != nil {
		return err
	}

	if preemptAllocRequest.Isolation == tfv1.IsolationModePartitioned && preemptAllocRequest.PartitionTemplateID != "" {
		partitionTflops, partitionVram, partitionErr := CalculatePartitionResourceUsage(
			gpuCopy.Status.Capacity.Tflops, gpuCopy.Status.GPUModel, preemptAllocRequest.PartitionTemplateID)
		if partitionErr == nil {
			gpuCopy.Status.Available.Tflops.Add(partitionTflops)
			gpuCopy.Status.Available.Vram.Add(partitionVram)
		} else {
			gpuCopy.Status.Available.Tflops.Add(reqTflops)
			gpuCopy.Status.Available.Vram.Add(preemptAllocRequest.Request.Vram)
		}
		delete(gpuCopy.Status.AllocatedPartitions, string(preemptAllocRequest.PodMeta.UID))
	} else if preemptAllocRequest.Isolation == tfv1.IsolationModeShared && gpuCopy.Status.Capacity != nil {
		gpuCopy.Status.Available = gpuCopy.Status.Capacity.DeepCopy()
	} else {
		gpuCopy.Status.Available.Tflops.Add(reqTflops)
		gpuCopy.Status.Available.Vram.Add(preemptAllocRequest.Request.Vram)
	}

	log.FromContext(s.ctx).V(4).Info("[PREEMPT-DBG] Simulated release on GPU",
		"gpu", gpuName,
		"node", gpuCopy.Status.NodeSelector[constants.KubernetesHostNameLabel],
		"victimWorkload", preemptAllocRequest.WorkloadNameNamespace.Name,
		"releasedTflops", reqTflops.String(),
		"releasedVram", preemptAllocRequest.Request.Vram.String(),
		"beforeAvailableTflops", beforeTflops,
		"afterAvailableTflops", gpuCopy.Status.Available.Tflops.String(),
		"beforeAvailableVram", beforeVram,
		"afterAvailableVram", gpuCopy.Status.Available.Vram.String(),
		"capacityTflops", gpuCopy.Status.Capacity.Tflops.String())
	return nil
}

func (s *GpuAllocator) addAffectedNodeGPUs(
	nodeGpuStore map[string]map[string]*tfv1.GPU,
	affectedNodes map[string]bool,
	includedGPUs map[string]bool,
	toFilterGPUs *[]*tfv1.GPU,
	releasedGPUCount int,
) {
	for nodeName := range affectedNodes {
		nodeGPUs := nodeGpuStore[nodeName]
		log.FromContext(s.ctx).V(4).Info("[PREEMPT-DBG] Adding other GPUs from affected node",
			"node", nodeName,
			"totalGPUsOnNode", len(nodeGPUs),
			"alreadyIncluded", len(includedGPUs))
		for _, gpu := range nodeGPUs {
			if !includedGPUs[gpu.Name] {
				*toFilterGPUs = append(*toFilterGPUs, gpu.DeepCopy())
				includedGPUs[gpu.Name] = true
			}
		}
		log.FromContext(s.ctx).V(4).Info("[PREEMPT-DBG] Finished adding GPUs from node",
			"node", nodeName,
			"addedGPUs", len(*toFilterGPUs)-releasedGPUCount,
			"totalToFilterGPUs", len(*toFilterGPUs))
	}
}

func (s *GpuAllocator) buildPreemptFilterRegistry(req *tfv1.AllocRequest) *filter.FilterRegistry {
	filterRegistry := s.filterRegistry

	if len(req.GPUIndices) > 0 {
		filterRegistry = filterRegistry.With(filter.NewGPUIndexFilter(req.GPUIndices))
	}
	if req.Isolation != "" {
		filterRegistry = filterRegistry.With(filter.NewGPUIsolationModeFilter(req.Isolation))
	}
	if req.Isolation == tfv1.IsolationModeShared {
		filterRegistry = filterRegistry.With(filter.NewSharedWholeGPUFilter())
	}
	if req.Isolation == tfv1.IsolationModePartitioned {
		maxPartitionsSnap, partitionTemplateSnap := GetPartitionConfigSnapshot()
		filterRegistry = filterRegistry.With(filter.NewPartitionTemplateFilter(req.Isolation, req.PartitionTemplateID, maxPartitionsSnap, partitionTemplateSnap))
	}
	filterRegistry = filterRegistry.With(filter.NewResourceFilter(req.Request))
	if req.GPUModel != "" {
		filterRegistry = filterRegistry.With(filter.NewGPUModelFilter(req.GPUModel))
	}
	if req.Count > 1 {
		filterRegistry = filterRegistry.With(filter.NewSameNodeFilter(req.Count))
	}
	if req.GPUVendor != "" {
		filterRegistry = filterRegistry.With(filter.NewGPUVendorFilter(req.GPUVendor))
	}

	return filterRegistry
}

func (s *GpuAllocator) Select(req *tfv1.AllocRequest, filteredGPUs []*tfv1.GPU) ([]*tfv1.GPU, error) {
	return s.SelectFromStore(req, filteredGPUs, s.GetNodeGpuStore())
}

// SelectFromStore selects GPUs using the supplied node GPU store for strategy
// node-level scoring. Defrag dry-runs pass their virtual budget here so
// filtering and selection observe the same simulated state.
func (s *GpuAllocator) SelectFromStore(
	req *tfv1.AllocRequest,
	filteredGPUs []*tfv1.GPU,
	nodeGpuStore map[string]map[string]*tfv1.GPU,
) ([]*tfv1.GPU, error) {
	pool := &tfv1.GPUPool{}
	if err := s.Get(s.ctx, client.ObjectKey{Name: req.PoolName}, pool); err != nil {
		return nil, fmt.Errorf("get pool %s: %w", req.PoolName, err)
	}

	schedulingConfigTemplate := &tfv1.SchedulingConfigTemplate{}
	if pool.Spec.SchedulingConfigTemplate != nil {
		if err := s.Get(s.ctx, client.ObjectKey{Name: *pool.Spec.SchedulingConfigTemplate}, schedulingConfigTemplate); err != nil {
			return nil, fmt.Errorf("get scheduling config template %s: %w", *pool.Spec.SchedulingConfigTemplate, err)
		}
	}

	strategy := NewStrategy(schedulingConfigTemplate.Spec.Placement.Mode, &config.GPUFitConfig{
		MaxWorkerPerNode: s.maxWorkerPerNode,
	}, nodeGpuStore)
	selectedGPUs, err := strategy.SelectGPUs(cloneGPUSlice(filteredGPUs), req.Count)
	if err != nil {
		return nil, fmt.Errorf("select GPU: %w", err)
	}

	// Return copies of the selected GPUs
	result := make([]*tfv1.GPU, len(selectedGPUs))
	for i, gpu := range selectedGPUs {
		result[i] = gpu.DeepCopy()
	}

	return result, nil
}

// GetMatchedPartition finds the best matching partition template for a request in partitioned mode.
// Returns the GPU, matched partition template, and partition UUID if a match is found.
// In partitioned mode, GPUs must have partition templates available, and we select the smallest
// template that can satisfy the request to minimize resource waste.
func (s *GpuAllocator) GetMatchedPartition(
	req *tfv1.AllocRequest,
	filteredGPUs []*tfv1.GPU,
) (*tfv1.GPU, *PartitionMatchResult, error) {
	// Only process partitioned mode requests
	if req.Isolation != tfv1.IsolationModePartitioned {
		return nil, nil, fmt.Errorf("GetMatchedPartition only supports partitioned isolation mode")
	}

	if len(filteredGPUs) == 0 {
		return nil, nil, fmt.Errorf("no GPUs available for partition matching")
	}

	var bestGPU *tfv1.GPU
	var bestMatch *PartitionMatchResult
	bestScore := math.MaxFloat64

	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()

	// Find the best GPU with the best matching partition template
	for _, gpu := range filteredGPUs {
		// Get partition templates from global config by GPU model (locked accessor)
		templateConfigs, hasTemplates := GetPartitionTemplates(gpu.Status.GPUModel)
		if !hasTemplates || len(templateConfigs) == 0 {
			continue // Skip GPUs without partition templates in config
		}
		// Match partition template (gets template info from config)
		match, err := MatchPartitionTemplate(gpu.Status, req)
		if err != nil {
			log.FromContext(s.ctx).V(5).Info("Failed to match partition template for GPU",
				"gpu", gpu.Name, "error", err)
			continue
		}

		if !match.CanAllocate {
			continue
		}

		// Check if GPU has enough resources (gets template info from config)
		if err := CheckPartitionAvailability(gpu, match.TemplateID); err != nil {
			log.FromContext(s.ctx).V(5).Info("GPU does not have available resources for partition",
				"gpu", gpu.Name, "error", err)
			continue
		}

		// Update best match if this is better (lower score = less waste)
		if match.Score < bestScore {
			bestGPU = gpu
			bestMatch = match
			bestScore = match.Score
		}
	}

	if bestGPU == nil || bestMatch == nil {
		return nil, nil, fmt.Errorf("no suitable partition template found for request: TFLOPs=%s, VRAM=%s",
			req.Request.Tflops.String(), req.Request.Vram.String())
	}

	return bestGPU, bestMatch, nil
}

func (s *GpuAllocator) requestedTflopsForGPU(gpu *tfv1.GPU, request tfv1.Resource) (resource.Quantity, error) {
	if !request.ComputePercent.IsZero() {
		if gpu == nil {
			return resource.Quantity{}, fmt.Errorf("GPU is nil for compute-percent request")
		}
		if gpu.Status.Capacity == nil {
			return resource.Quantity{}, fmt.Errorf("GPU %s has nil capacity for compute-percent request", gpu.Name)
		}
		requiredTflops := utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, request)
		return *requiredTflops, nil
	}
	return request.Tflops, nil
}

func (s *GpuAllocator) applyAllocationToGPU(gpu *tfv1.GPU, req *tfv1.AllocRequest, selectedGPU string) error {
	if gpu == nil {
		return fmt.Errorf("scheduled GPU %s not found in store", selectedGPU)
	}
	if gpu.Status.Available == nil {
		return fmt.Errorf("GPU %s has nil available resources", selectedGPU)
	}

	if req.Isolation == tfv1.IsolationModePartitioned && req.PartitionTemplateID != "" {
		return s.bindPartition(gpu, req, selectedGPU)
	}
	if req.Isolation == tfv1.IsolationModeShared {
		if gpu.Status.Capacity == nil ||
			!gpu.Status.Available.Tflops.Equal(gpu.Status.Capacity.Tflops) ||
			!gpu.Status.Available.Vram.Equal(gpu.Status.Capacity.Vram) ||
			len(gpu.Status.AllocatedPartitions) > 0 {
			return fmt.Errorf("GPU %s is not completely idle for shared whole-GPU allocation", selectedGPU)
		}
		gpu.Status.Available.Tflops = resource.Quantity{}
		gpu.Status.Available.Vram = resource.Quantity{}
		return nil
	}

	reqTflops, err := s.requestedTflopsForGPU(gpu, req.Request)
	if err != nil {
		return err
	}
	if gpu.Status.Available.Tflops.Cmp(reqTflops) < 0 {
		return fmt.Errorf("GPU %s insufficient TFLOPs: available %s, requested %s",
			selectedGPU, gpu.Status.Available.Tflops.String(), reqTflops.String())
	}
	if gpu.Status.Available.Vram.Cmp(req.Request.Vram) < 0 {
		return fmt.Errorf("GPU %s insufficient VRAM: available %s, requested %s",
			selectedGPU, gpu.Status.Available.Vram.String(), req.Request.Vram.String())
	}

	gpu.Status.Available.Tflops.Sub(reqTflops)
	gpu.Status.Available.Vram.Sub(req.Request.Vram)
	return nil
}

func (s *GpuAllocator) releaseAllocationFromGPU(gpu *tfv1.GPU, request *tfv1.AllocRequest, gpuName string) {
	if gpu == nil || request == nil {
		return
	}
	if gpu.Status.Capacity == nil {
		// Capacity recovery rebuilds Available from the remaining allocations.
		// Drop the departing partition even while resource usage is unknown.
		delete(gpu.Status.AllocatedPartitions, string(request.PodMeta.UID))
		log.FromContext(s.ctx).Info("Skipping resource release until GPU capacity recovers", "gpu", gpuName)
		return
	}
	if gpu.Status.Available == nil {
		// The committed ledger still includes this request. Restore its debit
		// before adding resources back, preserving every other worker's usage.
		s.recomputeGPUAvailableFromAllocations(gpu)
	}
	if request.Isolation == tfv1.IsolationModePartitioned && request.PartitionTemplateID != "" {
		s.deallocPartition(gpu, request, gpuName)
		return
	}
	if request.Isolation == tfv1.IsolationModeShared && gpu.Status.Capacity != nil {
		gpu.Status.Available = gpu.Status.Capacity.DeepCopy()
		return
	}
	reqTflops, err := s.requestedTflopsForGPU(gpu, request.Request)
	if err != nil {
		reqTflops = request.Request.Tflops
	}
	gpu.Status.Available.Tflops.Add(reqTflops)
	gpu.Status.Available.Vram.Add(request.Request.Vram)
}

func (s *GpuAllocator) snapshotAllocatedGPUsLocked(gpuNames []string) []*tfv1.GPU {
	result := make([]*tfv1.GPU, len(gpuNames))
	for i, gpuName := range gpuNames {
		key := types.NamespacedName{Name: gpuName}
		if gpu := s.gpuStore[key]; gpu != nil {
			result[i] = gpu.DeepCopy()
		}
	}
	return result
}

// Assume records a scheduler-only reservation without mutating committed GPU or quota state.
func (s *GpuAllocator) Assume(gpuNames []string, req *tfv1.AllocRequest) error {
	<-s.initializedCh
	if len(gpuNames) == 0 {
		return fmt.Errorf("no GPUs provided to assume")
	}

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	podUID := string(req.PodMeta.UID)
	if _, exists := s.uniqueAllocation[podUID]; exists {
		return fmt.Errorf("pod %s has already allocated GPUs", req.PodMeta.UID)
	}
	if _, exists := s.assumedAllocation[podUID]; exists {
		return fmt.Errorf("pod %s has already assumed GPUs", req.PodMeta.UID)
	}
	if err := s.quotaStore.CheckQuotaAvailable(req); err != nil {
		return err
	}

	gpuCopies := make(map[string]*tfv1.GPU, len(gpuNames))
	gpuNodeName := ""
	newDynamicLocks := make([]string, 0, len(gpuNames))
	clearNewDynamicLocks := func() {
		if s.isolationPolicy != tfv1.IsolationModePolicyDynamic {
			return
		}
		for _, gpuName := range newDynamicLocks {
			if s.clearDynamicModeIfUnusedLocked(gpuName) {
				s.markGPUDirty(types.NamespacedName{Name: gpuName})
			}
		}
	}
	assumeCompleted := false
	defer func() {
		if !assumeCompleted {
			clearNewDynamicLocks()
		}
	}()
	for _, gpuName := range gpuNames {
		gpu := s.gpuStore[types.NamespacedName{Name: gpuName}]
		if gpu == nil {
			return fmt.Errorf("scheduled GPU %s not found in store", gpuName)
		}
		if gpuNodeName == "" {
			gpuNodeName = gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
		}
		if s.isolationPolicy == tfv1.IsolationModePolicyDynamic &&
			gpu.Status.IsolationPolicy != tfv1.IsolationModePolicyDynamic {
			return fmt.Errorf("GPU %s has not advertised Dynamic isolation policy", gpuName)
		}
		if s.isolationPolicy != tfv1.IsolationModePolicyDynamic &&
			!isGPUIsolationCompatible(s.isolationPolicy, gpu, req.Isolation) {
			return fmt.Errorf("GPU %s is incompatible with %s isolation policy and mode %s",
				gpuName, s.isolationPolicy, req.Isolation)
		}
		gpuCopies[gpuName] = gpu.DeepCopy()
		if s.isolationPolicy == tfv1.IsolationModePolicyDynamic {
			if req.Isolation == tfv1.IsolationModePartitioned {
				return fmt.Errorf("dynamic policy does not support partitioned allocation")
			}
			if gpuCopies[gpuName].Status.DynamicIsolationConflict {
				return fmt.Errorf("GPU %s has a Dynamic isolation conflict", gpuName)
			}
			active := gpuCopies[gpuName].Status.ActiveIsolationMode
			if active != "" && active != req.Isolation {
				return fmt.Errorf("GPU %s is locked to isolation mode %s", gpuName, active)
			}
			if active == "" {
				gpuCopies[gpuName].Status.ActiveIsolationMode = req.Isolation
				newDynamicLocks = append(newDynamicLocks, gpuName)
			}
		}
	}

	s.applyAssumedAllocationsToGPUCopies(gpuCopies, s.assumedAllocation)

	for _, gpuName := range gpuNames {
		if err := s.applyAllocationToGPU(gpuCopies[gpuName], req, gpuName); err != nil {
			clearNewDynamicLocks()
			return err
		}
	}

	if s.maxWorkerPerNode > 0 {
		workerCounts := s.effectiveNodeWorkerCountsLocked()
		if workerCounts[gpuNodeName] >= s.maxWorkerPerNode {
			clearNewDynamicLocks()
			return fmt.Errorf("node %s reached max workers per node %d", gpuNodeName, s.maxWorkerPerNode)
		}
	}

	// Publish the card-level mode lock only after the complete request has
	// passed validation. Assume holds storeMutex, so no concurrent Assume can
	// observe a partially locked multi-GPU request. The lock is kept in the
	// real store while the request is assumed and is cleared by Forget/Rollback
	// when no allocation still references the GPU.
	if s.isolationPolicy == tfv1.IsolationModePolicyDynamic {
		for _, gpuName := range gpuNames {
			key := types.NamespacedName{Name: gpuName}
			gpu := s.gpuStore[key]
			if gpu != nil && gpu.Status.ActiveIsolationMode == "" {
				gpu.Status.ActiveIsolationMode = req.Isolation
				s.markGPUDirty(key)
			}
		}
	}

	req.GPUNames = append([]string(nil), gpuNames...)
	assumedReq := req.DeepCopy()
	s.assumedAllocation[podUID] = assumedReq
	s.assumedAllocationTimestamps[podUID] = time.Now()
	delete(s.uniqueDeallocation, podUID)
	s.quotaStore.AssumeQuota(req.WorkloadNameNamespace.Namespace, assumedReq)
	assumeCompleted = true

	return nil
}

// Commit converts a previously assumed allocation into a committed allocation.
func (s *GpuAllocator) Commit(podUID string) ([]*tfv1.GPU, error) {
	<-s.initializedCh

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	if req, exists := s.uniqueAllocation[podUID]; exists && req != nil {
		return s.snapshotAllocatedGPUsLocked(req.GPUNames), nil
	}

	req, exists := s.assumedAllocation[podUID]
	if !exists || req == nil {
		return nil, fmt.Errorf("pod %s has no assumed allocation to commit", podUID)
	}

	// Roll back per-GPU state and clear the assumed reservation/quota on any
	// failure during commit. Keeps the invariant: a failed Commit leaves no
	// assumed state behind, regardless of whether the caller also calls Forget.
	rollbackOnCommitFailure := func(appliedGPUKeys []types.NamespacedName) {
		// Remove the assumed ledger entry first so mode locks can be released
		// for GPUs that were validated but never reached applyAllocation.
		delete(s.assumedAllocation, podUID)
		delete(s.assumedAllocationTimestamps, podUID)
		for _, appliedKey := range appliedGPUKeys {
			appliedGPU := s.gpuStore[appliedKey]
			s.releaseAllocationFromGPU(appliedGPU, req, appliedKey.Name)
			removeRunningApp(s.ctx, appliedGPU, req)
			s.markGPUDirty(appliedKey)
		}
		if s.isolationPolicy == tfv1.IsolationModePolicyDynamic {
			for _, gpuName := range req.GPUNames {
				key := types.NamespacedName{Name: gpuName}
				if s.clearDynamicModeIfUnusedLocked(gpuName) {
					s.markGPUDirty(key)
				}
			}
		}
		s.quotaStore.ForgetAssumedQuota(req.WorkloadNameNamespace.Namespace, req)
	}

	gpuNodeName := ""
	appliedGPUKeys := make([]types.NamespacedName, 0, len(req.GPUNames))
	for _, gpuName := range req.GPUNames {
		key := types.NamespacedName{Name: gpuName}
		gpu := s.gpuStore[key]
		if gpu == nil {
			rollbackOnCommitFailure(appliedGPUKeys)
			return nil, fmt.Errorf("scheduled GPU %s not found in store", gpuName)
		}
		if gpuNodeName == "" {
			gpuNodeName = gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
		}
		if err := s.applyAllocationToGPU(gpu, req, gpuName); err != nil {
			rollbackOnCommitFailure(appliedGPUKeys)
			return nil, err
		}
		addRunningApp(s.ctx, gpu, req)
		s.markGPUDirty(key)
		appliedGPUKeys = append(appliedGPUKeys, key)
	}

	s.quotaStore.ForgetAssumedQuota(req.WorkloadNameNamespace.Namespace, req)
	s.quotaStore.AllocateQuota(req.WorkloadNameNamespace.Namespace, req)
	s.addAllocationMap(gpuNodeName, req.PodMeta)
	metrics.SetSchedulerMetrics(req.PoolName, true)

	log.FromContext(s.ctx).Info("GPU allocation committed",
		"namespace", req.WorkloadNameNamespace.Namespace,
		"workload", req.WorkloadNameNamespace.Name,
		"podName", req.PodMeta.Name,
		"gpu_count", req.Count,
		"gpuNames", req.GPUNames,
		"node", gpuNodeName,
		"tflops", req.Request.Tflops.String(),
		"vram", req.Request.Vram.String())

	s.uniqueAllocation[podUID] = req
	delete(s.assumedAllocation, podUID)
	delete(s.assumedAllocationTimestamps, podUID)
	delete(s.uniqueDeallocation, podUID)
	s.podNamespaceNsToPodUID[req.PodMeta.Namespace+"/"+req.PodMeta.Name] = podUID

	// NOTE: bindHandlers used to fire here, but Commit now runs in PreBind —
	// firing handlers at Commit time would report "Scheduled" before the
	// framework's Bind has actually happened, and PreBind may still roll the
	// commit back if annotation patching fails. PostBind is the unambiguous
	// "scheduling complete" point; it calls NotifyBound.
	return s.snapshotAllocatedGPUsLocked(req.GPUNames), nil
}

// NotifyBound fires the registered bind handlers (e.g. expander's
// "Scheduled" event / preSchedule removal) for an already-committed pod.
// Intended to be called from PostBind after the framework's Bind has
// successfully placed the pod, so handlers only see pods that truly reached
// the bound state.
func (s *GpuAllocator) NotifyBound(podUID string) {
	<-s.initializedCh
	s.storeMutex.RLock()
	req, exists := s.uniqueAllocation[podUID]
	handlers := s.bindHandlers
	s.storeMutex.RUnlock()
	if !exists || req == nil {
		return
	}
	for _, handler := range handlers {
		handler(req)
	}
}

// Forget removes a scheduler-only reservation that never became committed.
func (s *GpuAllocator) Forget(podUID string) error {
	<-s.initializedCh

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	req, exists := s.assumedAllocation[podUID]
	if !exists || req == nil {
		return nil
	}

	s.quotaStore.ForgetAssumedQuota(req.WorkloadNameNamespace.Namespace, req)
	delete(s.assumedAllocation, podUID)
	delete(s.assumedAllocationTimestamps, podUID)
	if s.isolationPolicy == tfv1.IsolationModePolicyDynamic {
		for _, gpuName := range req.GPUNames {
			key := types.NamespacedName{Name: gpuName}
			if s.clearDynamicModeIfUnusedLocked(gpuName) {
				s.markGPUDirty(key)
			}
		}
	}
	return nil
}

// Rollback releases a committed allocation so the pod can re-enter scheduling.
// It restores GPU available capacity, removes the running-app record, releases
// quota, and clears the per-pod allocator state. Unlike Dealloc, it does NOT
// set the uniqueDeallocation marker, so a subsequent Assume/Commit for the
// same podUID succeeds. Intended for use when a post-Commit step (e.g. PreBind
// pod annotation patch) fails and the scheduling cycle must abort.
// Idempotent: returns nil if podUID has no committed allocation.
func (s *GpuAllocator) Rollback(podUID string) error {
	<-s.initializedCh

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	request, exists := s.uniqueAllocation[podUID]
	if !exists || request == nil {
		return nil
	}

	nodeName := ""
	for _, gpuName := range request.GPUNames {
		gpuKey := types.NamespacedName{Name: gpuName}
		storeGPU, ok := s.gpuStore[gpuKey]
		if !ok {
			continue
		}
		s.releaseAllocationFromGPU(storeGPU, request, gpuName)
		if nodeName == "" {
			nodeName = storeGPU.Status.NodeSelector[constants.KubernetesHostNameLabel]
		}
		removeRunningApp(s.ctx, storeGPU, request)
		// Safety net: same rationale as Dealloc — if the GPU CR was reset
		// between Commit and Rollback, adding resources back could push
		// Available above Capacity.
		clampGPUAvailableToCapacity(storeGPU)
		s.markGPUDirty(gpuKey)
	}

	if nodeName != "" {
		delete(s.nodeWorkerStore[nodeName], types.NamespacedName{
			Name:      request.PodMeta.Name,
			Namespace: request.PodMeta.Namespace,
		})
	}
	delete(s.uniqueAllocation, podUID)
	if s.isolationPolicy == tfv1.IsolationModePolicyDynamic {
		for _, gpuName := range request.GPUNames {
			key := types.NamespacedName{Name: gpuName}
			if s.clearDynamicModeIfUnusedLocked(gpuName) {
				s.markGPUDirty(key)
			}
		}
	}
	delete(s.podNamespaceNsToPodUID, request.PodMeta.Namespace+"/"+request.PodMeta.Name)
	s.quotaStore.DeallocateQuota(request.WorkloadNameNamespace.Namespace, request)

	log.FromContext(s.ctx).Info("GPU allocation rolled back",
		"namespace", request.WorkloadNameNamespace.Namespace,
		"workload", request.WorkloadNameNamespace.Name,
		"podName", request.PodMeta.Name,
		"gpu_count", len(request.GPUNames),
		"gpuNames", request.GPUNames,
		"tflops", request.Request.Tflops.String(),
		"vram", request.Request.Vram.String())

	return nil
}

// clearDynamicModeIfUnusedLocked releases a Dynamic card mode lock once no
// committed or assumed request references the GPU. Caller must hold
// storeMutex. It returns true when the GPU status was changed.
func (s *GpuAllocator) clearDynamicModeIfUnusedLocked(gpuName string) bool {
	if s.isolationPolicy != tfv1.IsolationModePolicyDynamic || s.dynamicGPUHasAllocationLocked(gpuName) {
		return false
	}
	gpu := s.gpuStore[types.NamespacedName{Name: gpuName}]
	if gpu == nil || (gpu.Status.ActiveIsolationMode == "" && !gpu.Status.DynamicIsolationConflict) {
		return false
	}
	gpu.Status.ActiveIsolationMode = ""
	gpu.Status.DynamicIsolationConflict = false
	return true
}

// IsCommitted reports whether a committed allocation exists for podUID.
// Intended for observability and tests; production code should not branch on
// this since allocator state can change concurrently.
func (s *GpuAllocator) IsCommitted(podUID string) bool {
	<-s.initializedCh
	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()
	_, ok := s.uniqueAllocation[podUID]
	return ok
}

// UnreserveOrRollback releases any allocator state held for podUID, whether
// the pod is in the committed phase or only assumed. It is strongly idempotent:
// safe to call multiple times and safe to call when no state exists. Intended
// for the scheduler plugin's Unreserve callback and any failure-path cleanup
// that should not need to know the pod's current phase.
//
// Implementation: Rollback handles the committed case (no-op if absent), Forget
// handles the assumed case (no-op if absent). Calling both covers all three
// states (committed / assumed-only / nothing) without further branching.
func (s *GpuAllocator) UnreserveOrRollback(podUID string) error {
	if err := s.Rollback(podUID); err != nil {
		return err
	}
	return s.Forget(podUID)
}

// sweepStaleAssumedAllocationsLocked drops assumed entries that have outlived
// the TTL or have already been committed elsewhere. Called from
// reconcileAllocationState (startup) and the periodic cleanup ticker
// (steady-state) so namespace quota is not falsely inflated by orphaned
// assumed reservations (e.g. pod deleted mid-cycle without an Unreserve).
//
// Caller MUST hold storeMutex.Lock.
func (s *GpuAllocator) sweepStaleAssumedAllocationsLocked(now time.Time) int {
	swept := 0
	clearDynamicLocks := func(req *tfv1.AllocRequest) {
		if req == nil || s.isolationPolicy != tfv1.IsolationModePolicyDynamic {
			return
		}
		for _, gpuName := range req.GPUNames {
			if s.clearDynamicModeIfUnusedLocked(gpuName) {
				s.markGPUDirty(types.NamespacedName{Name: gpuName})
			}
		}
	}
	for uid, assumedReq := range s.assumedAllocation {
		if _, committed := s.uniqueAllocation[uid]; committed {
			delete(s.assumedAllocation, uid)
			delete(s.assumedAllocationTimestamps, uid)
			clearDynamicLocks(assumedReq)
			continue
		}
		ts, ok := s.assumedAllocationTimestamps[uid]
		if !ok {
			// No timestamp recorded — stamp it now and give it a fresh window.
			s.assumedAllocationTimestamps[uid] = now
			continue
		}
		// Gang pods may legitimately stay parked at Permit longer than the
		// default TTL (gang's indefinite-wait duration is ~100 years). Refresh
		// their timestamp instead of evicting, so the sweep window restarts
		// each time we observe the pod still waiting.
		if s.gangWaitingProbe != nil && s.gangWaitingProbe(uid) {
			s.assumedAllocationTimestamps[uid] = now
			continue
		}
		if now.Sub(ts) > s.assumedAllocationTTL {
			if assumedReq != nil {
				s.quotaStore.ForgetAssumedQuota(assumedReq.WorkloadNameNamespace.Namespace, assumedReq)
			}
			delete(s.assumedAllocation, uid)
			delete(s.assumedAllocationTimestamps, uid)
			clearDynamicLocks(assumedReq)
			log.FromContext(s.ctx).Info("evicted stale assumed allocation past TTL",
				"podUID", uid, "age", now.Sub(ts), "ttl", s.assumedAllocationTTL)
			swept++
		}
	}
	return swept
}

// Bind performs an atomic assume+commit for a caller that has already selected
// the target GPUs. On commit failure it releases the assumed reservation so the
// allocator state stays consistent regardless of the failure point.
func (s *GpuAllocator) Bind(
	gpuNames []string,
	req *tfv1.AllocRequest,
) ([]*tfv1.GPU, error) {
	if err := s.Assume(gpuNames, req); err != nil {
		return nil, err
	}
	committedGPUs, err := s.Commit(string(req.PodMeta.UID))
	if err != nil {
		_ = s.Forget(string(req.PodMeta.UID))
		return nil, err
	}
	return committedGPUs, nil
}

// Alloc filters + selects + binds in one call. Used by tests and any caller
// that does not go through the scheduler plugin's Reserve/PreBind/PostBind
// pipeline.
func (s *GpuAllocator) Alloc(req *tfv1.AllocRequest) ([]*tfv1.GPU, error) {
	s.allocateMutex.Lock()
	defer s.allocateMutex.Unlock()

	filteredGPUs, _, err := s.CheckQuotaAndFilter(s.ctx, req, false)
	if err != nil {
		metrics.SetSchedulerMetrics(req.PoolName, false)
		return nil, err
	}
	selectedGPUs, err := s.Select(req, filteredGPUs)
	if err != nil {
		metrics.SetSchedulerMetrics(req.PoolName, false)
		return nil, err
	}

	gpuNames := lo.Map(selectedGPUs, func(gpu *tfv1.GPU, _ int) string {
		return gpu.Name
	})
	return s.Bind(gpuNames, req)
}

func (s *GpuAllocator) CheckQuotaAndFilter(ctx context.Context, req *tfv1.AllocRequest, isSimulateSchedule bool) ([]*tfv1.GPU, []filter.FilterDetail, error) {
	<-s.initializedCh

	// TODO not support compute percent quota check yet, percent is related to GPU capacity, will bypass all quota check
	// Using Percent to configure GPU computing request is NOT Recommended way, should offer a toggle to enable/disable it
	if err := s.quotaStore.CheckQuotaAvailable(req); err != nil {
		return nil, nil, err
	}

	// Get GPUs from the pool using the in-memory store
	if req.PoolName == "" {
		return nil, nil, fmt.Errorf("GPU Pool name is empty, can not find GPUs")
	}
	poolGPUs := s.listGPUsFromPool(req.PoolName)
	if len(poolGPUs) == 0 {
		return nil, nil, fmt.Errorf("no gpu devices in pool %s", req.PoolName)
	}
	filteredGPUs, filterDetails, err := s.Filter(req, poolGPUs, isSimulateSchedule)
	if err != nil {
		return nil, nil, err
	}
	if len(filteredGPUs) == 0 {
		return nil, filterDetails, fmt.Errorf("no gpus available or valid in pool %s after filtering", req.PoolName)
	}

	if s.maxWorkerPerNode > 0 {
		s.storeMutex.RLock()
		workerCounts := s.effectiveNodeWorkerCountsLocked()
		// First pass: check if any filtering is needed
		needsFiltering := false
		for _, gpu := range filteredGPUs {
			nodeName := gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
			if workerCounts[nodeName] >= s.maxWorkerPerNode {
				needsFiltering = true
				break
			}
		}

		// Only allocate and filter if necessary
		if needsFiltering {
			finalFilteredGPUs := make([]*tfv1.GPU, 0, len(filteredGPUs))
			for _, gpu := range filteredGPUs {
				nodeName := gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
				if workerCounts[nodeName] < s.maxWorkerPerNode {
					finalFilteredGPUs = append(finalFilteredGPUs, gpu)
				}
			}
			filteredGPUs = finalFilteredGPUs
		}
		s.storeMutex.RUnlock()
	}

	return filteredGPUs, filterDetails, nil
}

func (s *GpuAllocator) DeallocAsync(
	workloadNameNamespace tfv1.NameNamespace,
	gpus []string,
	podMeta metav1.ObjectMeta,
) {
	go func() {
		retry := 0
		for {
			pod := &v1.Pod{}
			if err := s.Get(s.ctx, client.ObjectKey{Namespace: podMeta.Namespace, Name: podMeta.Name}, pod); err != nil {
				if errors.IsNotFound(err) {
					s.Dealloc(workloadNameNamespace, gpus, podMeta)
					return
				}
			}
			time.Sleep(utils.CalculateExponentialBackoffWithJitter(int64(retry)))
			retry++
		}
	}()
}

// Dealloc a request from gpu to release available resources on it.
func (s *GpuAllocator) Dealloc(
	workloadNameNamespace tfv1.NameNamespace,
	gpus []string,
	podMeta metav1.ObjectMeta,
) {
	<-s.initializedCh
	podUID := string(podMeta.UID)
	logger := log.FromContext(s.ctx)

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	request, exists := s.uniqueAllocation[podUID]
	if !exists || request == nil {
		// should not block finalizer
		logger.Error(fmt.Errorf("pod has not allocated GPUs"), "pod", podUID)
		return
	}

	if _, exists := s.uniqueDeallocation[podUID]; exists {
		delete(s.uniqueAllocation, podUID)
		// should not block finalizer
		logger.Error(fmt.Errorf("pod has already deallocated GPUs"), "pod", podUID)
		return
	}

	nodeName := ""
	for _, gpu := range gpus {
		// Get the GPU from the store
		gpuNameNs := types.NamespacedName{Name: gpu}
		storeGPU, exists := s.gpuStore[gpuNameNs]
		if !exists {
			logger.Error(fmt.Errorf("GPU not found in store"), "Failed to deallocate GPU", "name", gpu)
			continue
		}

		s.releaseAllocationFromGPU(storeGPU, request, gpu)

		if nodeName == "" {
			nodeName = storeGPU.Status.NodeSelector[constants.KubernetesHostNameLabel]
		}

		removeRunningApp(s.ctx, storeGPU, request)
		// Safety net: if the GPU CR was reset between Reserve and Dealloc (e.g.
		// hypervisor restart cleared status), Available wasn't actually subtracted
		// when this allocation was made, so adding it back here would push Available
		// above Capacity. Clamp to maintain the invariant Available <= Capacity.
		clampGPUAvailableToCapacity(storeGPU)

		s.markGPUDirty(gpuNameNs)
	}

	podKey := types.NamespacedName{Name: podMeta.Name, Namespace: podMeta.Namespace}
	if nodeName == "" {
		// Every gpu in gpus was already gone from gpuStore (e.g. its node
		// was torn down and handleGPUDelete ran before this Dealloc call),
		// so NodeSelector couldn't be read off any of them. Fall back to
		// scanning nodeWorkerStore for whichever node still lists this pod,
		// otherwise the pod's entry - and possibly its node's now-empty
		// entry - would never get reaped.
		for candidateNode, workers := range s.nodeWorkerStore {
			if _, ok := workers[podKey]; ok {
				nodeName = candidateNode
				break
			}
		}
	}

	// remove pod from nodeWorkerStore
	delete(s.nodeWorkerStore[nodeName], podKey)
	// handleGPUDelete leaves a node's nodeWorkerStore entry in place if it
	// still had workers when the node's last GPU disappeared (to avoid
	// discarding live bookkeeping); once the last worker also drains here,
	// and the node has no GPUs left either, there's nothing left to trigger
	// cleanup for this node again, so reap it now instead of leaving an
	// empty map behind forever.
	if nodeName != "" && len(s.nodeWorkerStore[nodeName]) == 0 && s.nodeGpuStore[nodeName] == nil {
		delete(s.nodeWorkerStore, nodeName)
	}
	delete(s.uniqueAllocation, podUID)
	if s.isolationPolicy == tfv1.IsolationModePolicyDynamic {
		for _, gpuName := range gpus {
			key := types.NamespacedName{Name: gpuName}
			if s.clearDynamicModeIfUnusedLocked(gpuName) {
				s.markGPUDirty(key)
			}
		}
	}
	delete(s.podNamespaceNsToPodUID, podMeta.Namespace+"/"+podMeta.Name)
	s.uniqueDeallocation[podUID] = struct{}{}

	// Deallocate quota resources in memory (atomic operation)
	s.quotaStore.DeallocateQuota(workloadNameNamespace.Namespace, request)

	logger.Info("GPU deallocation successful",
		"namespace", workloadNameNamespace.Namespace,
		"workload", workloadNameNamespace.Name,
		"podName", podMeta.Name,
		"gpu_count", len(gpus),
		"gpuNames", gpus,
		"tflops", request.Request.Tflops.String(),
		"vram", request.Request.Vram.String())
}

// dynamicGPUHasAllocationLocked reports whether any committed or assumed
// request still references a GPU. Caller must hold storeMutex.
func (s *GpuAllocator) dynamicGPUHasAllocationLocked(gpuName string) bool {
	for _, req := range s.uniqueAllocation {
		if req != nil && slices.Contains(req.GPUNames, gpuName) {
			return true
		}
	}
	for _, req := range s.assumedAllocation {
		if req != nil && slices.Contains(req.GPUNames, gpuName) {
			return true
		}
	}
	return false
}

// AdjustAllocation applies an in-place request/limit change to an existing
// pod allocation. It always pre-checks per-GPU capacity and namespace quota
// — including the limit dimension — regardless of which direction any single
// resource moves. Callers must not gate this check themselves: an autoscaler
// recommendation can grow Limits while leaving Requests flat (or shrinking
// them), and only the allocator has the full picture needed to validate that.
// With dryRun=true, no state is mutated; otherwise the allocator's per-pod
// state, per-GPU available, and the namespace quota usage are updated.
//
// Returns (remaining resource on the first failing GPU when capacity is
// exceeded, per-GPU request delta, per-GPU limit delta, error). Deltas are
// per-GPU (matching the units of request.Request/Limit) so callers can
// reconstruct the pre-adjust per-GPU values by subtracting the deltas from
// the new request/limit they passed in.
func (s *GpuAllocator) AdjustAllocation(ctx context.Context, adjustRequest tfv1.AdjustRequest, dryRun bool) (tfv1.Resource, tfv1.Resource, tfv1.Resource, error) {

	<-s.initializedCh
	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	request, exists := s.uniqueAllocation[adjustRequest.PodUID]
	if !exists || request == nil {
		return tfv1.Resource{}, tfv1.Resource{}, tfv1.Resource{}, fmt.Errorf("pod %s has not allocated GPUs", adjustRequest.PodUID)
	}

	deltaTFlopsRequest := adjustRequest.NewRequest.Tflops
	deltaTFlopsRequest.Sub(request.Request.Tflops)

	deltaVRAMRequest := adjustRequest.NewRequest.Vram
	deltaVRAMRequest.Sub(request.Request.Vram)

	deltaTFlopsLimit := adjustRequest.NewLimit.Tflops
	deltaTFlopsLimit.Sub(request.Limit.Tflops)

	deltaVRAMLimit := adjustRequest.NewLimit.Vram
	deltaVRAMLimit.Sub(request.Limit.Vram)

	// Per-GPU capacity check. Scale-down trivially passes (new <= old), so
	// running this unconditionally is safe and removes the previous brittle
	// dependency on a caller-supplied scale direction flag.
	for _, gpuName := range request.GPUNames {
		gpuNameNs := types.NamespacedName{Name: gpuName}
		gpu, exists := s.gpuStore[gpuNameNs]
		if !exists {
			return tfv1.Resource{}, tfv1.Resource{}, tfv1.Resource{}, fmt.Errorf("GPU not found in allocator store %s", gpuName)
		}
		if request.Isolation == tfv1.IsolationModeShared {
			if err := checkSharedRequestWithinGPUCapacity(gpu, adjustRequest.NewRequest); err != nil {
				return tfv1.Resource{}, tfv1.Resource{}, tfv1.Resource{}, err
			}
		} else if remain, err := s.checkGPUCapacityAndQuota(gpu, request.Request, adjustRequest.NewRequest); err != nil {
			return remain, tfv1.Resource{}, tfv1.Resource{}, err
		}
	}

	// Namespace quota check. Single-quota caps must compare against the absolute
	// new values; total-quota math is delta-based. CheckAdjustQuotaAvailable
	// handles both correctly.
	if err := s.quotaStore.CheckAdjustQuotaAvailable(&tfv1.AllocRequest{
		WorkloadNameNamespace: request.WorkloadNameNamespace,
		Count:                 uint(len(request.GPUNames)),
		Request:               adjustRequest.NewRequest,
		Limit:                 adjustRequest.NewLimit,
		GPUNames:              request.GPUNames,
		PodMeta:               request.PodMeta,
	}, request.Request, request.Limit); err != nil {
		return tfv1.Resource{}, tfv1.Resource{}, tfv1.Resource{}, err
	}

	// pre check passed, change GPU request and QuotaStore and markDirty to sync to Kubernetes
	if !dryRun {
		for _, gpuName := range request.GPUNames {
			gpuNameNs := types.NamespacedName{Name: gpuName}
			gpu := s.gpuStore[gpuNameNs]

			if request.Isolation != tfv1.IsolationModeShared {
				availableRes := gpu.Status.Available
				availableRes.Tflops.Sub(deltaTFlopsRequest)
				availableRes.Vram.Sub(deltaVRAMRequest)
			}

			s.markGPUDirty(gpuNameNs)
		}

		// Quota usage is tracked as the total across all GPUs of the workload,
		// matching the normal Alloc path which multiplies by allocation.Count via
		// Calculator.IncreaseUsage. AdjustQuota itself adds the deltas verbatim,
		// so we must scale single-GPU deltas by GPU count here. DeepCopy to avoid
		// mutating the per-GPU deltas we return to the caller.
		gpuCount := int64(len(request.GPUNames))
		scaledReqTflops := deltaTFlopsRequest.DeepCopy()
		scaledReqTflops.Mul(gpuCount)
		scaledReqVram := deltaVRAMRequest.DeepCopy()
		scaledReqVram.Mul(gpuCount)
		scaledLimitTflops := deltaTFlopsLimit.DeepCopy()
		scaledLimitTflops.Mul(gpuCount)
		scaledLimitVram := deltaVRAMLimit.DeepCopy()
		scaledLimitVram.Mul(gpuCount)

		s.quotaStore.AdjustQuota(request.PodMeta.Namespace, tfv1.Resource{
			Tflops: scaledReqTflops,
			Vram:   scaledReqVram,
		}, tfv1.Resource{
			Tflops: scaledLimitTflops,
			Vram:   scaledLimitVram,
		})
		request.Request = adjustRequest.NewRequest
		request.Limit = adjustRequest.NewLimit

		log.FromContext(s.ctx).Info("GPU resource allocation adjust successfully",
			"namespace", request.PodMeta.Namespace,
			"workload", request.WorkloadNameNamespace.Name,
			"pod", request.PodMeta.Name,
			"request tflops", request.Request.Tflops.String(),
			"request vram", request.Request.Vram.String(),
			"limit tflops", request.Limit.Tflops.String(),
			"limit vram", request.Limit.Vram.String())
	}
	return tfv1.Resource{}, tfv1.Resource{
			Tflops: deltaTFlopsRequest,
			Vram:   deltaVRAMRequest,
		}, tfv1.Resource{
			Tflops: deltaTFlopsLimit,
			Vram:   deltaVRAMLimit,
		}, nil
}

func checkSharedRequestWithinGPUCapacity(gpu *tfv1.GPU, requested tfv1.Resource) error {
	if gpu == nil || gpu.Status.Capacity == nil {
		return fmt.Errorf("GPU capacity is nil for shared whole-GPU allocation")
	}
	requiredTflops := requested.Tflops
	if !requested.ComputePercent.IsZero() {
		requiredTflops = *utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, requested)
	}
	if gpu.Status.Capacity.Tflops.Cmp(requiredTflops) < 0 ||
		gpu.Status.Capacity.Vram.Cmp(requested.Vram) < 0 {
		return ScalingQuotaExceededError
	}
	return nil
}

func (s *GpuAllocator) ListNonUsingNodes() sets.Set[string] {
	<-s.initializedCh
	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()

	set := sets.New[string]()
	for nodeName, podNames := range s.nodeWorkerStore {
		// If using by TF, the node can not be used by original scheduler
		// If using by other scheduler, won't record as TF worker, thus the map is empty
		// Return non using nodes can ensure original scheduler not conflict with TF
		if len(podNames) == 0 {
			set.Insert(nodeName)
		}
	}
	return set
}

func (s *GpuAllocator) HasAllocation(podIdentifier types.NamespacedName) bool {
	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()
	podUID := s.podNamespaceNsToPodUID[podIdentifier.String()]
	if podUID == "" {
		return false
	}
	_, exists := s.uniqueAllocation[podUID]
	return exists
}

func (s *GpuAllocator) DeallocByPodIdentifier(ctx context.Context, podIdentifier types.NamespacedName) {
	// Read allocation info under RLock to avoid data race on maps
	s.storeMutex.RLock()
	podUID := s.podNamespaceNsToPodUID[podIdentifier.String()]
	request, exists := s.uniqueAllocation[podUID]
	s.storeMutex.RUnlock()

	if exists && request != nil {
		s.Dealloc(request.WorkloadNameNamespace, request.GPUNames, request.PodMeta)
	}
}

func (s *GpuAllocator) GetAllocationReqByNodeName(nodeName string) []*tfv1.AllocRequest {
	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()

	allocRequests := make([]*tfv1.AllocRequest, 0, 8)
	workers, exists := s.nodeWorkerStore[nodeName]
	if !exists || workers == nil {
		return allocRequests
	}
	for workerName := range workers {
		podUID := s.podNamespaceNsToPodUID[workerName.String()]
		if podUID == "" {
			continue
		}
		if request, exists := s.uniqueAllocation[podUID]; exists {
			allocRequests = append(allocRequests, request)
		}
	}
	return allocRequests
}

func (s *GpuAllocator) checkGPUCapacityAndQuota(gpu *tfv1.GPU, oldRes, newRes tfv1.Resource) (tfv1.Resource, error) {
	if gpu.Status.Available == nil {
		return tfv1.Resource{}, fmt.Errorf("GPU available is nil, skip check")
	}
	remainTflops := gpu.Status.Available.Tflops.DeepCopy()
	remainVram := gpu.Status.Available.Vram.DeepCopy()
	remainRes := tfv1.Resource{
		Tflops: remainTflops,
		Vram:   remainVram,
	}

	// Get actual TFLOPs values, converting from ComputePercent if needed
	var oldTflops, newTflops resource.Quantity
	if !oldRes.ComputePercent.IsZero() {
		requiredTflops := utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, oldRes)
		oldTflops = *requiredTflops
	} else {
		oldTflops = oldRes.Tflops
	}
	if !newRes.ComputePercent.IsZero() {
		requiredTflops := utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, newRes)
		newTflops = *requiredTflops
	} else {
		newTflops = newRes.Tflops
	}

	// Only growth needs room. A GPU whose capacity was lowered below what is
	// already allocated has negative headroom; a request that shrinks or stays
	// the same must still be accepted there, it is how the GPU fits again.
	remainTflops.Add(oldTflops)
	remainTflops.Sub(newTflops)
	if newTflops.Cmp(oldTflops) > 0 && remainTflops.Cmp(resource.Quantity{}) < 0 {
		return remainRes, ScalingQuotaExceededError
	}

	remainVram.Add(oldRes.Vram)
	remainVram.Sub(newRes.Vram)
	if newRes.Vram.Cmp(oldRes.Vram) > 0 && remainVram.Cmp(resource.Quantity{}) < 0 {
		return remainRes, ScalingQuotaExceededError
	}
	return remainRes, nil
}

func (s *GpuAllocator) GetQuotaStore() *quota.QuotaStore {
	return s.quotaStore
}

type scoredGPU struct {
	nodeName string
	gpuName  string
	score    int
}

func (s *GpuAllocator) GetScoringStrategy(cfg *config.GPUFitConfig, req *tfv1.AllocRequest) Strategy {
	return NewStrategy(s.getPlacementMode(s.ctx, req.PoolName), cfg, s.GetNodeGpuStore())
}

// First level is k8s node name, second level is GPU name, value is score
func (s *GpuAllocator) Score(
	ctx context.Context, strategy Strategy, req *tfv1.AllocRequest, nodeGPUs map[string][]*tfv1.GPU,
) map[string]map[string]int {
	result := make(map[string]map[string]int, len(nodeGPUs))
	allScores := make([]scoredGPU, 0, len(nodeGPUs))

	for nodeName, gpus := range nodeGPUs {
		for _, gpu := range gpus {
			res := strategy.Score(gpu, true)

			// making Pending GPU to lower score, prefer not scheduling to them
			if gpu.Status.Phase == tfv1.TensorFusionGPUPhasePending {
				res = res / 4
			}

			if _, exists := result[nodeName]; !exists {
				result[nodeName] = make(map[string]int, len(gpus))
			}
			result[nodeName][gpu.Name] = res
			allScores = append(allScores, scoredGPU{
				nodeName: nodeName,
				gpuName:  gpu.Name,
				score:    res,
			})
		}
	}

	if log.FromContext(ctx).V(5).Enabled() {
		log.FromContext(ctx).Info("GPU scheduler score stage completed", "pod", req.PodMeta.Name, "top score gpus", strings.Join(topScoreItems(allScores), ", "))
	}
	return result
}

func topScoreItems(allScores []scoredGPU) []string {
	sort.Slice(allScores, func(i, j int) bool {
		return allScores[i].score > allScores[j].score
	})
	// Get top N (10 at most) scored GPUs
	topN := min(len(allScores), 10)

	// Format top scores for logging
	topScores := make([]string, topN)
	for i := range topN {
		topScores[i] = fmt.Sprintf("%s/%s:%d", allScores[i].nodeName, allScores[i].gpuName, allScores[i].score)
	}
	return topScores
}

// startSyncLoop starts a goroutine that periodically syncs the in-memory store with Kubernetes
func (s *GpuAllocator) startSyncLoop(ctx context.Context) {
	log := log.FromContext(ctx)
	ticker := time.NewTicker(s.syncInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ticker.C:
			// Sync changes back to Kubernetes
			s.syncToK8s(ctx)
		case <-ctx.Done():
			log.Info("Stopping GPU allocator sync loop")
			return
		}
	}
}

// Stop stops all background goroutines
func (s *GpuAllocator) Stop() {
	// Stop all goroutines by canceling the context
	if s.cancel != nil {
		s.cancel()
	}
}

// InitGPUAndQuotaStore initializes both GPU store and quota store from Kubernetes
func (s *GpuAllocator) InitGPUAndQuotaStore() error {
	err := error(nil)
	s.initGPUStoreOnce.Do(func() {
		err = s.initGPUAndQuotaStore()
	})
	return err
}

func (s *GpuAllocator) initGPUAndQuotaStore() error {
	log := log.FromContext(s.ctx)

	// Initialize GPU store
	log.Info("Initializing GPU store")
	gpus := &tfv1.GPUList{}
	if err := s.List(s.ctx, gpus); err != nil {
		return fmt.Errorf("list GPUs: %w", err)
	}
	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()
	s.gpuStore = make(map[types.NamespacedName]*tfv1.GPU, len(gpus.Items))
	s.nodeGpuStore = make(map[string]map[string]*tfv1.GPU, len(gpus.Items)/2)

	for i := range gpus.Items {
		gpu := gpus.Items[i].DeepCopy()
		key := types.NamespacedName{Name: gpu.Name}
		s.gpuStore[key] = gpu

		if gpu.Status.Capacity == nil {
			// not a valid GPU, skip for now until updated by informer
			continue
		}
		if s.gpuStore[key].Status.Available == nil {
			s.gpuStore[key].Status.Available = gpu.Status.Capacity.DeepCopy()
		}

		gpuNodeName := gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
		if gpuNodeName != "" {
			if _, exists := s.nodeGpuStore[gpuNodeName]; !exists {
				s.nodeGpuStore[gpuNodeName] = make(map[string]*tfv1.GPU, 4)
			}
			s.nodeGpuStore[gpuNodeName][gpu.Name] = gpu
		}

		pool := gpu.Labels[constants.GpuPoolKey]
		if pool != "" {
			if _, exists := s.poolGpuStore[pool]; !exists {
				s.poolGpuStore[pool] = make(map[string]*tfv1.GPU, 128)
			}
			s.poolGpuStore[pool][gpu.Name] = gpu
		}
	}
	log.Info("GPU store initialized", "count", len(s.gpuStore))

	// Initialize quota store
	if err := s.quotaStore.InitQuotaStore(); err != nil {
		return fmt.Errorf("initialize quota store: %w", err)
	}

	return nil
}

var indexSetupOnce sync.Once

// SetupWithManager sets up the GpuAllocator with the Manager.
func (s *GpuAllocator) SetupWithManager(ctx context.Context, mgr manager.Manager) error {
	log.FromContext(ctx).Info("Setting up GPU watches with manager")
	err := mgr.Add(manager.RunnableFunc(func(ctx context.Context) error {
		log := log.FromContext(ctx)
		// Create a context with cancel function for the sync loop. Stop must
		// really end the loop: an allocator that was stopped but kept syncing
		// would keep publishing its own, by then outdated, figures.
		syncCtx, cancel := context.WithCancel(ctx)
		s.cancel = cancel

		if s.eventRecorder == nil {
			s.eventRecorder = mgr.GetEventRecorder("GPUAllocator")
		}

		// Initialize the GPU store and quota store, list all CR to memory
		if err := s.InitGPUAndQuotaStore(); err != nil {
			log.Error(err, "Failed to initialize GPU and quota store")
			return err
		}

		// reconcile allocation state based on existing workers, run only when it's elected as leader
		// and only if it's leader, it will start allocating resources to workers, and start sync loop here
		s.ReconcileAllocationState()
		log.Info("GPU store data reconciled")

		// ensure the indexer is set up only once
		var indexErr error
		indexSetupOnce.Do(func() {
			indexErr = mgr.GetCache().IndexField(ctx, &tfv1.GPU{}, "metadata.name", func(obj client.Object) []string {
				return []string{obj.GetName()}
			})
		})
		if indexErr != nil {
			return fmt.Errorf("failed to setup indexer for field metadata.name: %w", indexErr)
		}
		err := s.StartInformerForGPU(ctx, mgr)
		if err != nil {
			return err
		}
		err = s.quotaStore.StartInformerForGPUQuota(ctx, mgr)
		if err != nil {
			return err
		}
		// unlock all pending allocation/deallocation/scale operations after first initialization
		s.SetAllocatorReady()

		// Start the background sync goroutine
		go s.startSyncLoop(syncCtx)
		return nil
	}))
	return err
}

func (s *GpuAllocator) SetAllocatorReady() {
	s.indexAllocator.SetReady()
	close(s.initializedCh)
}

func (s *GpuAllocator) StartInformerForGPU(ctx context.Context, mgr manager.Manager) error {
	log := log.FromContext(ctx)

	informer, err := mgr.GetCache().GetInformer(ctx, &tfv1.GPU{})
	if err != nil {
		return fmt.Errorf("failed to get GPU informer: %w", err)
	}

	// Add event handlers
	_, err = informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc: func(obj any) {
			gpu, ok := obj.(*tfv1.GPU)
			if !ok {
				log.Error(fmt.Errorf("unexpected type"), "expected GPU")
				return
			}
			s.handleGPUCreate(ctx, gpu)
		},
		DeleteFunc: func(obj any) {
			gpu, ok := obj.(*tfv1.GPU)
			if !ok {
				// When a delete is dropped, the relist will notice a GPU in the store not
				// in the list, leading to the insertion of a tombstone object which contains
				// the deleted key/value.
				tombstone, ok := obj.(cache.DeletedFinalStateUnknown)
				if !ok {
					log.Error(fmt.Errorf("unexpected type"), "expected GPU or tombstone")
					return
				}
				gpu, ok = tombstone.Obj.(*tfv1.GPU)
				if !ok {
					log.Error(fmt.Errorf("unexpected type"), "expected GPU in tombstone")
					return
				}
			}
			s.handleGPUDelete(ctx, gpu)
		},
		UpdateFunc: func(oldObj, newObj any) {
			newGPU, ok := newObj.(*tfv1.GPU)
			if !ok {
				log.Error(fmt.Errorf("unexpected type"), "expected new GPU")
				return
			}
			s.handleGPUUpdate(ctx, newGPU)
		},
	})
	return err
}

// handleGPUCreate handles GPU creation events
func (s *GpuAllocator) handleGPUCreate(ctx context.Context, gpu *tfv1.GPU) {
	log := log.FromContext(ctx)
	key := types.NamespacedName{Name: gpu.Name}

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	if s.gpuStore[key] != nil {
		if gpu.Status.GPUModel != "" && gpu.Status.Capacity != nil {
			mu.Lock()
			if _, exists := GPUCapacityMap[gpu.Status.GPUModel]; !exists {
				GPUCapacityMap[gpu.Status.GPUModel] = *gpu.Status.Capacity
			}
			mu.Unlock()
		}
		// The store was listed before the informer started, so this event can
		// already carry a newer capacity than the one the store was built with.
		s.handleGPUUpdateCapacityDiff(s.gpuStore[key], gpu)
		syncGPUMetadataAndStatusFromCluster(s.gpuStore[key], gpu)
		s.republishAvailableIfClusterDiffers(key, gpu)
		log.V(6).Info("GPU already exists in store", "name", key.Name)
		return
	}

	// Add GPU to store
	gpuInMem := gpu.DeepCopy()
	if gpuInMem.Status.Capacity == nil {
		gpuInMem.Status.Capacity = &tfv1.Resource{}
	}
	if gpuInMem.Status.Available == nil {
		gpuInMem.Status.Available = gpuInMem.Status.Capacity.DeepCopy()
	}
	s.gpuStore[key] = gpuInMem

	s.addOrUpdateGPUMaps(gpuInMem)
	log.Info("Added GPU to store", "name", key.Name, "phase", gpu.Status.Phase)
}

// handleGPUDelete handles GPU deletion events
func (s *GpuAllocator) handleGPUDelete(ctx context.Context, gpu *tfv1.GPU) {
	log := log.FromContext(ctx)
	key := types.NamespacedName{Name: gpu.Name}

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	// Remove GPU from store
	delete(s.gpuStore, key)
	s.forgetGPUOvercommit(key)
	// Remove all secondary indexes using the last known metadata.
	s.removeGPUFromMaps(gpu)
	log.Info("Removed GPU from store", "name", key.Name)
}

// handleGPUUpdate handles GPU update events
func (s *GpuAllocator) handleGPUUpdate(ctx context.Context, gpu *tfv1.GPU) {
	log := log.FromContext(ctx)
	key := types.NamespacedName{Name: gpu.Name}

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	if old, ok := s.gpuStore[key]; ok && old != nil {
		// The node and pool indexes are keyed by mutable GPU metadata. Remove
		// the old entries before syncing the new metadata, otherwise a GPU that
		// moves nodes or pools remains reachable through its old index.
		s.removeGPUFromMaps(old)
		s.handleGPUUpdateCapacityDiff(old, gpu)

		// should never update available and runningApps here, to avoid circular update
		syncGPUMetadataAndStatusFromCluster(old, gpu)
		s.republishAvailableIfClusterDiffers(key, gpu)
		log.V(6).Info("Updated GPU in store (preserve Available)", "name", key.Name, "phase", gpu.Status.Phase)
	} else {
		gpuInMem := gpu.DeepCopy()
		if gpuInMem.Status.Capacity == nil {
			gpuInMem.Status.Capacity = &tfv1.Resource{}
		}
		if gpuInMem.Status.Available == nil {
			gpuInMem.Status.Available = gpuInMem.Status.Capacity.DeepCopy()
		}
		s.gpuStore[key] = gpuInMem
		log.V(6).Info("Updated GPU in store (new entry)", "name", key.Name, "phase", gpu.Status.Phase)
	}

	s.addOrUpdateGPUMaps(s.gpuStore[key])
}

// removeGPUFromMaps removes a GPU from the secondary node and pool indexes.
// Callers must hold storeMutex.
func (s *GpuAllocator) removeGPUFromMaps(gpu *tfv1.GPU) {
	if gpu == nil {
		return
	}

	if gpu.Status.NodeSelector != nil {
		nodeName := gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
		if gpuMap := s.nodeGpuStore[nodeName]; gpuMap != nil {
			delete(gpuMap, gpu.Name)
			// A node's last GPU being removed almost always means the node
			// itself is gone (terminated/scaled down). Drop the now-empty
			// entry too, otherwise it lingers in nodeGpuStore forever and
			// keeps showing up as a defunct defrag budget target.
			if len(gpuMap) == 0 {
				delete(s.nodeGpuStore, nodeName)
				// GPU removal does not guarantee that worker bookkeeping has
				// already drained, so only reap an empty worker map here.
				if len(s.nodeWorkerStore[nodeName]) == 0 {
					delete(s.nodeWorkerStore, nodeName)
				}
			}
		}
	}

	if gpu.Labels != nil {
		pool := gpu.Labels[constants.GpuPoolKey]
		if pool != "" {
			if gpuMap := s.poolGpuStore[pool]; gpuMap != nil {
				delete(gpuMap, gpu.Name)
				if len(gpuMap) == 0 {
					delete(s.poolGpuStore, pool)
				}
			}
		}
	}
}

func (s *GpuAllocator) addOrUpdateGPUMaps(gpuInMem *tfv1.GPU) {
	if gpuInMem == nil {
		return
	}
	if gpuInMem.Status.NodeSelector != nil {
		gpuNodeName := gpuInMem.Status.NodeSelector[constants.KubernetesHostNameLabel]
		if gpuNodeName != "" {
			if _, exists := s.nodeGpuStore[gpuNodeName]; !exists {
				s.nodeGpuStore[gpuNodeName] = make(map[string]*tfv1.GPU, 4)
			}
			s.nodeGpuStore[gpuNodeName][gpuInMem.Name] = gpuInMem
			if _, exists := s.nodeWorkerStore[gpuNodeName]; !exists {
				s.nodeWorkerStore[gpuNodeName] = make(map[types.NamespacedName]struct{}, 4)
			}
		}

	}

	if gpuInMem.Labels != nil {
		pool := gpuInMem.Labels[constants.GpuPoolKey]
		if pool != "" {
			if _, exists := s.poolGpuStore[pool]; !exists {
				s.poolGpuStore[pool] = make(map[string]*tfv1.GPU, 128)
			}
			s.poolGpuStore[pool][gpuInMem.Name] = gpuInMem
		}
	}

	if gpuInMem.Status.GPUModel != "" && gpuInMem.Status.Capacity != nil {
		mu.Lock()
		GPUCapacityMap[gpuInMem.Status.GPUModel] = *gpuInMem.Status.Capacity
		mu.Unlock()
	}
}

func syncGPUMetadataAndStatusFromCluster(old *tfv1.GPU, gpu *tfv1.GPU) {
	old.Annotations = gpu.Annotations
	old.Labels = gpu.Labels
	old.ResourceVersion = gpu.ResourceVersion
	old.Generation = gpu.Generation
	old.OwnerReferences = gpu.OwnerReferences
	old.Kind = gpu.Kind
	old.APIVersion = gpu.APIVersion
	old.Status.Phase = gpu.Status.Phase
	old.Status.Message = gpu.Status.Message
	old.Status.UUID = gpu.Status.UUID
	old.Status.NodeSelector = gpu.Status.NodeSelector
	old.Status.GPUModel = gpu.Status.GPUModel
	old.Status.UsedBy = gpu.Status.UsedBy
	old.Status.Vendor = gpu.Status.Vendor
	old.Status.NUMANode = gpu.Status.NUMANode
	if gpu.Status.Topology != nil {
		old.Status.Topology = gpu.Status.Topology.DeepCopy()
	} else {
		old.Status.Topology = nil
	}
	old.Status.Index = gpu.Status.Index
	old.Status.IsolationMode = gpu.Status.IsolationMode
	old.Status.IsolationPolicy = gpu.Status.IsolationPolicy
	// Don't overwrite AllocatedPartitions as that's managed by the allocator
}

// handleGPUUpdateCapacityDiff takes over the capacity the node agent published
// for a GPU and settles Available against it. Caller must hold s.storeMutex.
//
// The capacity of a GPU that already carries allocations can change in either
// direction: the node agent is upgraded, or the hardware table it reads the
// TFLOPS figure from is corrected. Available is then rebuilt as
// capacity - allocations from uniqueAllocation, the ledger a restart rebuilds
// from the worker Pods, so a capacity that changed while the operator was
// running and one that changed while it was down end in the same figures.
// Adding the capacity difference to Available would not: a compute-percent
// request, a partition template and a shared whole-GPU allocation all occupy
// an amount that depends on the capacity itself.
//
// Available may come out negative here when the new capacity is below what is
// allocated. Nothing is evicted; the negative headroom is what keeps new
// placements away from the GPU until enough is released, and it is published
// as zero (see publishedGPUAvailable).
func (s *GpuAllocator) handleGPUUpdateCapacityDiff(old, gpu *tfv1.GPU) {
	if gpu == nil || gpu.Status.Capacity == nil {
		return
	}
	if old.Status.Capacity == nil || old.Status.Available == nil {
		old.Status.Capacity = gpu.Status.Capacity.DeepCopy()
		s.recomputeGPUAvailableFromAllocations(old)
		return
	}

	if old.Status.Capacity.Tflops.Equal(gpu.Status.Capacity.Tflops) &&
		old.Status.Capacity.Vram.Equal(gpu.Status.Capacity.Vram) {
		// Safety net: a stale Dealloc can still drift Available above Capacity
		// (the observable symptom). Clamp to invariant.
		clampGPUAvailableToCapacity(old)
		return
	}

	previousCapacity := old.Status.Capacity.DeepCopy()
	old.Status.Capacity.Tflops = gpu.Status.Capacity.Tflops.DeepCopy()
	old.Status.Capacity.Vram = gpu.Status.Capacity.Vram.DeepCopy()
	s.recomputeGPUAvailableFromAllocations(old)

	log.FromContext(s.ctx).Info("GPU capacity changed, available rebuilt from allocations",
		"gpu", old.Name,
		"capacitySource", gpu.Annotations[constants.GPUTflopsCapacitySourceAnnotation],
		"previousCapacityTflops", previousCapacity.Tflops.String(),
		"previousCapacityVram", previousCapacity.Vram.String(),
		"capacityTflops", old.Status.Capacity.Tflops.String(),
		"capacityVram", old.Status.Capacity.Vram.String(),
		"headroomTflops", old.Status.Available.Tflops.String(),
		"headroomVram", old.Status.Available.Vram.String())
}

// republishAvailableIfClusterDiffers queues a status sync when the allocation
// figures on the API server are not the ones the allocator would publish.
// Caller must hold s.storeMutex.
//
// The allocator owns status.available, runningApps and allocatedPartitions: it
// never reads them back from the cluster after start-up. The node agent writes
// the GPU status too. A current agent leaves these fields alone, except that
// it settles available itself when it publishes a different capacity; an agent
// that predates that writes back the whole status it read earlier, which can
// undo what the allocator published in between. Such a write changes nothing
// the allocator tracks, so nothing would queue the GPU again and the stale
// figures would stay until the next allocation on that GPU. The sync queued
// here is a no-op once both sides agree, so the two cannot ping-pong.
func (s *GpuAllocator) republishAvailableIfClusterDiffers(key types.NamespacedName, clusterGPU *tfv1.GPU) {
	stored := s.gpuStore[key]
	if stored == nil || clusterGPU == nil || clusterGPU.Status.Capacity == nil ||
		stored.Status.Capacity == nil || stored.Status.Available == nil {
		// Not a valid GPU yet, the node agent has not reported its capacity.
		return
	}

	// A capacity change can move the GPU into or out of over-commit without
	// changing the published figure (zero either way); the sync is where that
	// transition is reported.
	_, _, overcommitted := gpuOvercommit(stored)
	s.overcommittedGPULock.Lock()
	_, reported := s.overcommittedGPUs[key]
	s.overcommittedGPULock.Unlock()
	if overcommitted != reported {
		s.markGPUDirty(key)
		return
	}

	want := publishedGPUAvailable(stored.Status.Available)
	got := clusterGPU.Status.Available
	if got != nil && got.Tflops.Equal(want.Tflops) && got.Vram.Equal(want.Vram) &&
		len(clusterGPU.Status.RunningApps) == len(stored.Status.RunningApps) &&
		len(clusterGPU.Status.AllocatedPartitions) == len(stored.Status.AllocatedPartitions) {
		return
	}
	s.markGPUDirty(key)
}

// recomputeGPUAvailableFromAllocations resets gpu.Status.Available to Capacity,
// then subtracts every active allocation that references this GPU. Caller must
// hold s.storeMutex.
func (s *GpuAllocator) recomputeGPUAvailableFromAllocations(gpu *tfv1.GPU) {
	if gpu == nil || gpu.Status.Capacity == nil {
		return
	}
	available := gpu.Status.Capacity.DeepCopy()
	for _, req := range s.uniqueAllocation {
		if req == nil {
			continue
		}
		for _, name := range req.GPUNames {
			if name != gpu.Name {
				continue
			}
			if req.Isolation == tfv1.IsolationModeShared {
				available.Tflops = resource.Quantity{}
				available.Vram = resource.Quantity{}
				gpu.Status.Available = available
				return
			}
			if req.Isolation == tfv1.IsolationModePartitioned && req.PartitionTemplateID != "" {
				tflops, vram, err := CalculatePartitionResourceUsage(gpu.Status.Capacity.Tflops, gpu.Status.GPUModel, req.PartitionTemplateID)
				if err != nil {
					// Unknown partition usage must not make the card look idle.
					gpu.Status.Available = &tfv1.Resource{}
					return
				}
				available.Tflops.Sub(tflops)
				available.Vram.Sub(vram)
				continue
			}
			if !req.Request.ComputePercent.IsZero() {
				tflops := utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, req.Request)
				available.Tflops.Sub(*tflops)
			} else {
				available.Tflops.Sub(req.Request.Tflops)
			}
			available.Vram.Sub(req.Request.Vram)
		}
	}
	gpu.Status.Available = available
}

// clampGPUAvailableToCapacity enforces the invariant Available <= Capacity for
// both tflops and vram. This is defense-in-depth against any code path that
// adds resources back to Available without a matching prior subtraction
// (e.g., GPU CR reset + Dealloc of a pod that survived the reset).
func clampGPUAvailableToCapacity(gpu *tfv1.GPU) {
	if gpu == nil || gpu.Status.Capacity == nil || gpu.Status.Available == nil {
		return
	}
	if gpu.Status.Available.Tflops.Cmp(gpu.Status.Capacity.Tflops) > 0 {
		gpu.Status.Available.Tflops = gpu.Status.Capacity.Tflops.DeepCopy()
	}
	if gpu.Status.Available.Vram.Cmp(gpu.Status.Capacity.Vram) > 0 {
		gpu.Status.Available.Vram = gpu.Status.Capacity.Vram.DeepCopy()
	}
}

// publishedGPUAvailable returns Available in the form that leaves the
// allocator: status.available on the API server and reporting snapshots. It is
// a copy with each resource floored at zero.
//
// Inside the store Available is the signed headroom capacity - allocations.
// It is negative for a resource only while a GPU is over-committed, i.e. its
// capacity was lowered below what running workloads already hold. Keeping the
// sign there is what makes every allocate / release / resize / preemption
// calculation stay exact through that state, and what refuses any new
// placement (a request of zero included) until the GPU fits again. Readers
// outside the allocator get zero: there is nothing to hand out.
func publishedGPUAvailable(available *tfv1.Resource) *tfv1.Resource {
	if available == nil {
		return nil
	}
	published := available.DeepCopy()
	if published.Tflops.Sign() < 0 {
		published.Tflops = resource.Quantity{}
	}
	if published.Vram.Sign() < 0 {
		published.Vram = resource.Quantity{}
	}
	return published
}

// gpuOvercommit returns by how much the allocations on a GPU exceed its
// capacity, per resource, and whether they exceed it at all.
func gpuOvercommit(gpu *tfv1.GPU) (tflops, vram resource.Quantity, overcommitted bool) {
	if gpu == nil || gpu.Status.Available == nil {
		return tflops, vram, false
	}
	if gpu.Status.Available.Tflops.Sign() < 0 {
		tflops = gpu.Status.Available.Tflops.DeepCopy()
		tflops.Neg()
		overcommitted = true
	}
	if gpu.Status.Available.Vram.Sign() < 0 {
		vram = gpu.Status.Available.Vram.DeepCopy()
		vram.Neg()
		overcommitted = true
	}
	return tflops, vram, overcommitted
}

// reportGPUOvercommitChange logs and records an Event when a GPU becomes
// over-committed and when it fits again. It runs for every GPU about to be
// synced, and every change of Available queues a sync, so no transition is
// missed and a GPU that stays over-committed is reported once, not per sync.
// A restarted operator reports the GPUs it finds over-committed once more.
// Caller must hold s.storeMutex (read or write).
func (s *GpuAllocator) reportGPUOvercommitChange(key types.NamespacedName, gpu *tfv1.GPU) {
	overTflops, overVram, overcommitted := gpuOvercommit(gpu)

	s.overcommittedGPULock.Lock()
	_, wasOvercommitted := s.overcommittedGPUs[key]
	switch {
	case overcommitted && !wasOvercommitted:
		if s.overcommittedGPUs == nil {
			s.overcommittedGPUs = make(map[types.NamespacedName]struct{})
		}
		s.overcommittedGPUs[key] = struct{}{}
	case !overcommitted && wasOvercommitted:
		delete(s.overcommittedGPUs, key)
	}
	s.overcommittedGPULock.Unlock()

	if overcommitted == wasOvercommitted || gpu.Status.Capacity == nil {
		return
	}

	logger := log.FromContext(s.ctx)
	s.overcommittedGPULock.Lock()
	report, summary := s.overcommitReports.allow(key, overcommitted, overcommitNow())
	s.overcommittedGPULock.Unlock()
	if summary > 0 {
		logger.Info("[Warning] GPUs kept changing between over-committed and fitting; "+
			"changes that were not reported one by one", "count", summary, "within", overcommitReportInterval.String())
	}
	if !report {
		return
	}
	if overcommitted {
		logger.Info("[Warning] GPU capacity is below what is already allocated; "+
			"running workloads are kept, new placements on this GPU are refused until it fits again",
			"gpu", gpu.Name,
			"capacitySource", gpu.Annotations[constants.GPUTflopsCapacitySourceAnnotation],
			"capacityTflops", gpu.Status.Capacity.Tflops.String(),
			"capacityVram", gpu.Status.Capacity.Vram.String(),
			"overcommittedTflops", overTflops.String(),
			"overcommittedVram", overVram.String(),
			"runningApps", len(gpu.Status.RunningApps))
		if s.eventRecorder != nil {
			s.eventRecorder.Eventf(gpu.DeepCopy(), nil, v1.EventTypeWarning, "GPUOvercommitted", "BlockPlacement",
				"Capacity (tflops %s, vram %s) is below what is already allocated by tflops %s, vram %s. "+
					"Running workloads are kept; new placements on this GPU are refused until it fits again.",
				gpu.Status.Capacity.Tflops.String(), gpu.Status.Capacity.Vram.String(),
				overTflops.String(), overVram.String())
		}
		return
	}
	logger.Info("GPU allocations fit its capacity again, placements on this GPU are accepted",
		"gpu", gpu.Name,
		"capacityTflops", gpu.Status.Capacity.Tflops.String(),
		"capacityVram", gpu.Status.Capacity.Vram.String(),
		"availableTflops", gpu.Status.Available.Tflops.String(),
		"availableVram", gpu.Status.Available.Vram.String())
	if s.eventRecorder != nil {
		s.eventRecorder.Eventf(gpu.DeepCopy(), nil, v1.EventTypeNormal, "GPUOvercommitResolved", "AllowPlacement",
			"Allocations fit the capacity (tflops %s, vram %s) again; placements on this GPU are accepted.",
			gpu.Status.Capacity.Tflops.String(), gpu.Status.Capacity.Vram.String())
	}
}

// A GPU whose allocations sit at its capacity can cross it with every sync, and
// a corrected hardware table changes the capacity of every GPU of a model at
// once. Reports of over-commit changes (the log line and the Event) are
// therefore limited: one per GPU and direction per overcommitReportInterval,
// and overcommitReportBurst in all per interval. What exceeds that is counted
// and logged as one line when the interval ends. The state itself, and with it
// the refusal of new placements, is never limited.
const (
	overcommitReportInterval = 5 * time.Minute
	overcommitReportBurst    = 20
)

// overcommitNow is the clock of the report limiter, replaced in tests.
var overcommitNow = time.Now

type overcommitReportKey struct {
	gpu           types.NamespacedName
	overcommitted bool
}

type overcommitReportLimiter struct {
	last        map[overcommitReportKey]time.Time
	windowStart time.Time
	reported    int
	suppressed  int
}

// allow says whether a change may be reported now, and returns the number of
// changes that went unreported in the interval that just ended (to be logged
// as one line), zero in the middle of an interval.
func (l *overcommitReportLimiter) allow(gpu types.NamespacedName, overcommitted bool, now time.Time) (report bool, summary int) {
	if l.last == nil {
		l.last = make(map[overcommitReportKey]time.Time)
	}
	if now.Sub(l.windowStart) >= overcommitReportInterval || now.Before(l.windowStart) {
		summary = l.suppressed
		l.windowStart, l.reported, l.suppressed = now, 0, 0
		for key, at := range l.last {
			if now.Sub(at) >= overcommitReportInterval {
				delete(l.last, key)
			}
		}
	}
	key := overcommitReportKey{gpu: gpu, overcommitted: overcommitted}
	if at, seen := l.last[key]; (seen && now.Sub(at) < overcommitReportInterval && !now.Before(at)) ||
		l.reported >= overcommitReportBurst {
		l.suppressed++
		return false, summary
	}
	l.last[key] = now
	l.reported++
	return true, summary
}

// forgetGPUOvercommit drops the over-commit record of a GPU that left the store.
func (s *GpuAllocator) forgetGPUOvercommit(key types.NamespacedName) {
	s.overcommittedGPULock.Lock()
	delete(s.overcommittedGPUs, key)
	s.overcommittedGPULock.Unlock()
}

// syncToK8s syncs the modified GPUs and quotas from in-memory store to Kubernetes
func (s *GpuAllocator) syncToK8s(ctx context.Context) {
	// Sync GPU status
	s.SyncGPUsToK8s()

	// Sync quota status
	s.quotaStore.SyncQuotasToK8s(ctx)
}

// SyncGPUsToK8s syncs GPU status to Kubernetes
func (s *GpuAllocator) SyncGPUsToK8s() {
	log := log.FromContext(s.ctx)
	s.dirtyQueueLock.Lock()
	// Get all dirty GPUs and clear the queue
	dirtyGPUs := make([]types.NamespacedName, 0, len(s.dirtyQueue))
	for key := range s.dirtyQueue {
		dirtyGPUs = append(dirtyGPUs, key)
	}
	s.dirtyQueue = make(map[types.NamespacedName]struct{}, 16)
	s.dirtyQueueLock.Unlock()

	// No dirty GPUs to sync
	if len(dirtyGPUs) == 0 {
		return
	}

	s.storeMutex.RLock()
	defer s.storeMutex.RUnlock()

	dirtyNodes := make(map[string]struct{})

	for _, key := range dirtyGPUs {
		gpu, exists := s.gpuStore[key]
		if !exists {
			continue
		}
		s.reportGPUOvercommitChange(key, gpu)

		dirtyNodes[utils.GPUNodeNameOfGPU(gpu)] = struct{}{}

		// Update the GPU status in Kubernetes with retry on conflict
		// Get the latest version, update status, and retry on conflict
		if err := retry.RetryOnConflict(retry.DefaultBackoff, func() error {
			// Get the latest version before attempting an update
			latest := &tfv1.GPU{}
			if err := s.Get(s.ctx, key, latest); err != nil {
				if errors.IsNotFound(err) {
					// skip not existing resource to avoid infinite loop
					log.V(6).Info("GPU not found, skipping update", "gpu", key.String())
					return nil // return nil to stop retry
				}
				return err
			}
			// Apply our status updates to the latest version. Available is
			// published floored at zero, as a copy: the store keeps the signed
			// headroom of an over-committed GPU.
			latest.Status.Available = publishedGPUAvailable(gpu.Status.Available)
			latest.Status.RunningApps = gpu.Status.RunningApps
			latest.Status.AllocatedPartitions = gpu.Status.AllocatedPartitions
			latest.Status.ActiveIsolationMode = gpu.Status.ActiveIsolationMode
			latest.Status.DynamicIsolationConflict = gpu.Status.DynamicIsolationConflict

			// Attempt to update with the latest version
			return s.Status().Update(s.ctx, latest)
		}); err != nil {
			// If update fails after retries, put the GPU back in the dirty queue
			s.dirtyQueueLock.Lock()
			s.dirtyQueue[key] = struct{}{}
			s.dirtyQueueLock.Unlock()
			log.Error(err, "Failed to update GPU status after retries, will retry later", "gpu", key.String())
		}
	}

	for nodeName := range dirtyNodes {
		// First, get the current node to check if annotations exist
		node := &tfv1.GPUNode{}
		nodeKey := client.ObjectKey{Name: nodeName}
		if err := s.Get(s.ctx, nodeKey, node); err != nil {
			log.Error(err, "Failed to get GPU node for updating last report time", "node", nodeName)
			continue
		}

		var patch []byte
		timeValue := time.Now().Format(time.RFC3339)
		encodedKey := utils.EscapeJSONPointer(constants.LastSyncTimeAnnotationKey)

		// Check if annotations already exist
		if node.Annotations == nil {
			// Create annotations if they don't exist
			patch = []byte(`[{
			"op": "add",
				"path": "/metadata/annotations",
				"value": {
					"` + constants.LastSyncTimeAnnotationKey + `": "` + timeValue + `"
				}
			}]`)
		} else {
			// Add to existing annotations
			patch = []byte(`[{
				"op": "add",
				"path": "/metadata/annotations/` + encodedKey + `",
				"value": "` + timeValue + `"
		}]`)
		}

		err := retry.RetryOnConflict(retry.DefaultBackoff, func() error {
			return s.Patch(s.ctx, &tfv1.GPUNode{
				ObjectMeta: metav1.ObjectMeta{
					Name: nodeName,
				},
			}, client.RawPatch(types.JSONPatchType, patch))
		})
		if err != nil {
			log.Error(err, "Failed to update GPU node last report time, allocation state may be inconsistent", "node", nodeName)
		}
	}
}

// listGPUsFromPool gets GPUs from the specified pool using the in-memory store
func (s *GpuAllocator) listGPUsFromPool(poolName string) []*tfv1.GPU {
	s.storeMutex.RLock()
	gpus := cloneGPUSlice(lo.Values(s.poolGpuStore[poolName]))
	assumedAllocations := cloneAllocRequestMap(s.assumedAllocation)
	s.storeMutex.RUnlock()

	if len(assumedAllocations) == 0 {
		return gpus
	}

	gpuIndex := make(map[string]*tfv1.GPU, len(gpus))
	for _, gpu := range gpus {
		if gpu == nil {
			continue
		}
		gpuIndex[gpu.Name] = gpu
	}
	s.applyAssumedAllocationsToGPUCopies(gpuIndex, assumedAllocations)
	return gpus
}

func (s *GpuAllocator) markGPUDirty(key types.NamespacedName) {
	s.dirtyQueueLock.Lock()
	defer s.dirtyQueueLock.Unlock()
	s.dirtyQueue[key] = struct{}{}
}

func (s *GpuAllocator) markGPUDirtyLocked(key types.NamespacedName) {
	s.dirtyQueue[key] = struct{}{}
}

// When it's leader, should reconcile state based on existing workers
// this function is run inside storeMutex lock
func (s *GpuAllocator) ReconcileAllocationState() {
	s.reconcileWorkerOnce.Do(func() {
		s.reconcileAllocationState()
		go s.startWorkerCleanUpChecker()
	})
}

func (s *GpuAllocator) ReconcileAllocationStateForTesting() {
	s.reconcileAllocationState()
}

func (s *GpuAllocator) CheckQuotaAndFilterSingleNodePreempt(
	nodeName string, allocReq *tfv1.AllocRequest, toPreemptPods sets.Set[types.NamespacedName],
) error {
	<-s.initializedCh

	// Read allocation maps under RLock to avoid data race
	s.storeMutex.RLock()

	log.FromContext(s.ctx).V(4).Info("[PREEMPT] CheckQuotaAndFilterSingleNodePreempt start",
		"node", nodeName,
		"requiredGPUs", allocReq.Count,
		"victimsFromScheduler", toPreemptPods.Len(),
		"workersOnNode", len(s.nodeWorkerStore[nodeName]),
		"victimNames", toPreemptPods.UnsortedList())
	// Only need to check total quotas when preempting
	toPreemptUsage := &tfv1.GPUResourceUsage{
		Requests: tfv1.Resource{
			Tflops: resource.Quantity{},
			Vram:   resource.Quantity{},
		},
		Limits: tfv1.Resource{
			Tflops: resource.Quantity{},
			Vram:   resource.Quantity{},
		},
	}
	workers := s.nodeWorkerStore[nodeName]
	preemptAllocRequests := make([]*tfv1.AllocRequest, 0, len(workers))
	for workerName := range workers {
		if !toPreemptPods.Has(workerName) {
			continue
		}
		podUID := s.podNamespaceNsToPodUID[workerName.String()]
		if podUID == "" {
			continue
		}
		existingAllocation := s.uniqueAllocation[podUID]
		if existingAllocation == nil {
			continue
		}
		// Get actual TFLOPs values, converting from ComputePercent if needed
		// We need GPU capacity to convert, so we get it from the first GPU of the allocation
		var reqTflops, limitTflops resource.Quantity
		if len(existingAllocation.GPUNames) > 0 {
			gpuNameNs := types.NamespacedName{Name: existingAllocation.GPUNames[0]}
			if gpu, exists := s.gpuStore[gpuNameNs]; exists && gpu.Status.Capacity != nil {
				if !existingAllocation.Request.ComputePercent.IsZero() {
					requiredTflops := utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, existingAllocation.Request)
					reqTflops = *requiredTflops
				} else {
					reqTflops = existingAllocation.Request.Tflops
				}
				if !existingAllocation.Limit.ComputePercent.IsZero() {
					requiredTflops := utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, existingAllocation.Limit)
					limitTflops = *requiredTflops
				} else {
					limitTflops = existingAllocation.Limit.Tflops
				}
			} else {
				// Fallback to direct TFLOPs if GPU not found
				reqTflops = existingAllocation.Request.Tflops
				limitTflops = existingAllocation.Limit.Tflops
			}
		} else {
			// Fallback to direct TFLOPs if no GPUs
			reqTflops = existingAllocation.Request.Tflops
			limitTflops = existingAllocation.Limit.Tflops
		}

		// Multiply by Count because each GPU contributes to total usage
		// For multi-GPU pods, all resources (TFLOPs and VRAM) should be multiplied by GPU count
		// Note: value assignment in Go creates a copy, safe to Mul directly
		count := int64(existingAllocation.Count)
		reqTflops.Mul(count)
		toPreemptUsage.Requests.Tflops.Add(reqTflops)

		limitTflops.Mul(count)
		toPreemptUsage.Limits.Tflops.Add(limitTflops)

		// Value assignment creates a copy, safe to modify
		reqVram := existingAllocation.Request.Vram.DeepCopy()
		reqVram.Mul(count)
		toPreemptUsage.Requests.Vram.Add(reqVram)
		limitVram := existingAllocation.Limit.Vram.DeepCopy()
		limitVram.Mul(count)
		toPreemptUsage.Limits.Vram.Add(limitVram)

		preemptAllocRequests = append(preemptAllocRequests, existingAllocation)
	}

	log.FromContext(s.ctx).V(4).Info("[PREEMPT] preemptAllocRequests built",
		"node", nodeName,
		"preemptAllocRequestsCount", len(preemptAllocRequests),
		"victimsFromScheduler", toPreemptPods.Len())

	if log.FromContext(s.ctx).V(5).Enabled() {
		log.FromContext(s.ctx).V(5).Info("Preempting node and check quotas", "nodeName", nodeName, "toPreemptUsage", toPreemptUsage)
	}

	// Release RLock before calling FilterWithPreempt which acquires its own locks
	s.storeMutex.RUnlock()

	if err := s.quotaStore.CheckTotalQuotaRelaxed(allocReq, toPreemptUsage); err != nil {
		return fmt.Errorf("quota check failed during preempt: %w", err)
	}

	// Get GPUs from the pool using the in-memory store
	if allocReq.PoolName == "" {
		return fmt.Errorf("GPU Pool name is empty, can not find GPUs during preempt")
	}
	log.FromContext(s.ctx).V(4).Info("[PREEMPT] CheckQuotaAndFilterSingleNodePreempt: allocReq details",
		"node", nodeName,
		"count", allocReq.Count,
		"requestTflops", allocReq.Request.Tflops.String(),
		"requestComputePercent", allocReq.Request.ComputePercent.String(),
		"requestVram", allocReq.Request.Vram.String(),
		"limitTflops", allocReq.Limit.Tflops.String(),
		"limitVram", allocReq.Limit.Vram.String(),
		"poolName", allocReq.PoolName,
		"gpuModel", allocReq.GPUModel,
		"workload", allocReq.WorkloadNameNamespace.Name)
	filteredGPUs, _, err := s.FilterWithPreempt(allocReq, preemptAllocRequests, nodeName)
	if err != nil {
		return err
	}
	if len(filteredGPUs) < int(allocReq.Count) {
		log.FromContext(s.ctx).V(4).Info("[PREEMPT] not enough GPUs after filter during preempt",
			"node", nodeName,
			"requiredGPUs", allocReq.Count,
			"filteredGPUsCount", len(filteredGPUs),
			"preemptAllocRequestsCount", len(preemptAllocRequests))
		return fmt.Errorf("no gpus available or valid in pool %s after filtering during preempt", allocReq.PoolName)
	}
	return nil
}

func (s *GpuAllocator) reconcileAllocationState() {
	ctx := s.ctx
	logger := log.FromContext(ctx)
	policy := s.IsolationPolicy()

	workers := &v1.PodList{}
	if err := s.List(ctx, workers, client.MatchingLabels(map[string]string{
		constants.LabelComponent: constants.ComponentWorker,
	})); err != nil {
		logger.Error(err, "Failed to list Workloads to reconcile allocation state")
		return
	}

	workers.Items = s.filterAndRegisterExistingWorkers(workers.Items)

	// Dynamic migration bridge: v1 Worker Pods already carry the GPU UUIDs and
	// workload isolation annotations. Recover their per-GPU mode lock before
	// rebuilding resource accounting; no v1 GPU status field is required.
	recoveredModes := make(map[types.NamespacedName]tfv1.IsolationModeType)
	modeConflicts := make(map[types.NamespacedName]bool)
	if policy == tfv1.IsolationModePolicyDynamic {
		recoveredModes, modeConflicts = recoverDynamicIsolationModes(workers.Items, s.uniqueAllocation)
	}

	actualAvailableMap := make(map[types.NamespacedName]*tfv1.Resource)
	actualRunningAppsMap := make(map[types.NamespacedName][]*tfv1.RunningAppDetail)

	s.storeMutex.Lock()
	defer s.storeMutex.Unlock()

	s.sweepStaleAssumedAllocationsLocked(time.Now())

	for gpuKey, gpu := range s.gpuStore {
		if policy == tfv1.IsolationModePolicyDynamic {
			if modeConflicts[gpuKey] {
				gpu.Status.ActiveIsolationMode = ""
				gpu.Status.DynamicIsolationConflict = true
			} else {
				gpu.Status.ActiveIsolationMode = recoveredModes[gpuKey]
				gpu.Status.DynamicIsolationConflict = false
			}
		}
		if gpu.Status.Capacity != nil {
			actualAvailableMap[gpuKey] = gpu.Status.Capacity.DeepCopy()
			actualRunningAppsMap[gpuKey] = gpu.Status.RunningApps
			gpu.Status.RunningApps = []*tfv1.RunningAppDetail{}

			// Clear AllocatedPartitions - will be rebuilt from workers
			gpu.Status.AllocatedPartitions = make(map[string]tfv1.AllocatedPartition)
		}

		// This is important for progressive migration mode
		// No workers, but node contains GPU, need include into nodeWorkerStore with empty map
		gpuNodeName := gpu.Status.NodeSelector[constants.KubernetesHostNameLabel]
		if _, exists := s.nodeWorkerStore[gpuNodeName]; !exists {
			s.nodeWorkerStore[gpuNodeName] = make(map[types.NamespacedName]struct{}, 4)
		}
	}

	for _, worker := range workers.Items {
		allocRequest := s.uniqueAllocation[string(worker.UID)]
		gpuIds := worker.Annotations[constants.GPUDeviceIDsAnnotation]
		gpuIdsList := strings.SplitSeq(gpuIds, ",")

		for gpuId := range gpuIdsList {
			gpuKey := types.NamespacedName{Name: gpuId}
			gpu := s.gpuStore[gpuKey]
			if gpu == nil {
				continue
			}

			gpuAvailableRes, ok := actualAvailableMap[gpuKey]
			if ok {
				// Handle partitioned mode differently
				if allocRequest.Isolation == tfv1.IsolationModePartitioned && allocRequest.PartitionTemplateID != "" {
					// Calculate partition resource usage from config
					partitionTflops, partitionVram, err := CalculatePartitionResourceUsage(gpu.Status.Capacity.Tflops, gpu.Status.GPUModel, allocRequest.PartitionTemplateID)
					if err == nil {
						gpuAvailableRes.Tflops.Sub(partitionTflops)
						gpuAvailableRes.Vram.Sub(partitionVram)

						// Rebuild AllocatedPartitions using podUID as key
						if gpu.Status.AllocatedPartitions == nil {
							gpu.Status.AllocatedPartitions = make(map[string]tfv1.AllocatedPartition, 4)
						}
						podUID := string(worker.UID)
						// During reconciliation, preserve existing slot assignments if available
						existingPartition, exists := gpu.Status.AllocatedPartitions[podUID]
						allocatedPartition := tfv1.AllocatedPartition{
							TemplateID:  allocRequest.PartitionTemplateID,
							PodUID:      podUID,
							PodName:     worker.Name,
							Namespace:   worker.Namespace,
							AllocatedAt: metav1.Now(), // Use current time for reconciliation
						}
						// Preserve existing slot assignments if they exist
						if exists {
							allocatedPartition.AllocatedSlotStart = existingPartition.AllocatedSlotStart
							allocatedPartition.AllocatedSlotEnd = existingPartition.AllocatedSlotEnd
						}
						gpu.Status.AllocatedPartitions[podUID] = allocatedPartition
					} else {
						logger.Info("[WARNING] Partition template not found in config during reconciliation, can not calculate correct resource usage",
							"gpu", gpuId, "template", allocRequest.PartitionTemplateID, "error", err)
					}
				} else if allocRequest.Isolation == tfv1.IsolationModeShared {
					gpuAvailableRes.Tflops = resource.Quantity{}
					gpuAvailableRes.Vram = resource.Quantity{}
				} else {
					// Non-partitioned mode
					var reqTflops resource.Quantity
					if !allocRequest.Request.ComputePercent.IsZero() {
						requiredTflops := utils.ComputePercentToTflops(gpu.Status.Capacity.Tflops, allocRequest.Request)
						reqTflops = *requiredTflops
					} else {
						reqTflops = allocRequest.Request.Tflops
					}
					gpuAvailableRes.Tflops.Sub(reqTflops)
					gpuAvailableRes.Vram.Sub(allocRequest.Request.Vram)
				}
			}
			addRunningApp(ctx, gpu, allocRequest)
		}
	}

	for gpuKey, gpu := range s.gpuStore {
		if gpu.Status.Capacity == nil {
			log.FromContext(ctx).Info("[Warning] GPU capacity is nil, skip reconcile", "gpu", gpuKey.Name)
			continue
		}
		sameTflops := gpu.Status.Available != nil && gpu.Status.Available.Tflops.Equal(actualAvailableMap[gpuKey].Tflops)
		sameVRAM := gpu.Status.Available != nil && gpu.Status.Available.Vram.Equal(actualAvailableMap[gpuKey].Vram)
		if !sameTflops || !sameVRAM {
			if gpu.Status.Available == nil {
				gpu.Status.Available = &tfv1.Resource{}
			}
			gpu.Status.Available.Tflops = actualAvailableMap[gpuKey].Tflops
			gpu.Status.Available.Vram = actualAvailableMap[gpuKey].Vram
			s.markGPUDirtyLocked(gpuKey)
			log.FromContext(ctx).Info("Correcting gpu available resources", "gpu", gpuKey.Name, "tflops", gpu.Status.Available.Tflops.String(), "vram", gpu.Status.Available.Vram.String())
		} else if _, _, overcommitted := gpuOvercommit(gpu); overcommitted {
			// An operator that predates the zero floor published the negative
			// headroom as is. The store figure is right, the published one is
			// not: sync it, which also reports the over-commit once.
			s.markGPUDirtyLocked(gpuKey)
		}

		if !equality.Semantic.DeepEqual(gpu.Status.RunningApps, actualRunningAppsMap[gpuKey]) {
			s.markGPUDirtyLocked(gpuKey)
			log.FromContext(ctx).Info("Correcting gpu running apps", "gpu", gpuKey.Name, "runningApps", len(gpu.Status.RunningApps))
		}

		// Mark GPU dirty if AllocatedPartitions need to be synced
		// (they are already updated in the loop above, just need to sync to K8s)
		if len(gpu.Status.AllocatedPartitions) > 0 {
			s.markGPUDirtyLocked(gpuKey)
		}
	}
	// reconcile quota store state
	s.quotaStore.ReconcileQuotaStore(ctx, s.uniqueAllocation)
	log.FromContext(ctx).Info("Quota store data reconciled")
}

// filterAndRegisterExistingWorkers rebuilds the allocator's authoritative
// worker maps from scheduled worker Pods with committed GPU annotations.
func (s *GpuAllocator) filterAndRegisterExistingWorkers(workers []v1.Pod) []v1.Pod {
	logger := log.FromContext(s.ctx)
	activeWorkers := make([]v1.Pod, 0, len(workers))
	for _, worker := range workers {
		scheduled := worker.Spec.NodeName != ""
		// Finalizer cleanup runs independently of kubelet termination. A deleting
		// worker may still use its GPU after our finalizer has been removed.
		stopped := utils.IsPodStopped(&worker)
		hasGPUAnnotation := worker.Annotations[constants.GPUDeviceIDsAnnotation] != ""
		if !scheduled || stopped || !hasGPUAnnotation {
			continue
		}

		allocRequest, msg, err := s.ComposeAllocationRequest(&worker)
		if err != nil {
			logger.Error(err, "Failed to compose allocation request for existing worker Pod, annotation may not be valid", "pod", worker.Name, "msg", msg)
			continue
		}
		s.uniqueAllocation[string(worker.UID)] = allocRequest
		s.podNamespaceNsToPodUID[worker.Namespace+"/"+worker.Name] = string(worker.UID)
		s.addAllocationMap(worker.Spec.NodeName, worker.ObjectMeta)
		if utils.IsPodPending(&worker) {
			s.indexAllocator.ReconcileLockState(&worker)
		}
		activeWorkers = append(activeWorkers, worker)
	}
	return activeWorkers
}

func recoverDynamicIsolationModes(
	workers []v1.Pod,
	allocations map[string]*tfv1.AllocRequest,
) (map[types.NamespacedName]tfv1.IsolationModeType, map[types.NamespacedName]bool) {
	recoveredModes := make(map[types.NamespacedName]tfv1.IsolationModeType)
	modeConflicts := make(map[types.NamespacedName]bool)
	for _, worker := range workers {
		alloc := allocations[string(worker.UID)]
		for gpuID := range strings.SplitSeq(worker.Annotations[constants.GPUDeviceIDsAnnotation], ",") {
			gpuID = strings.TrimSpace(gpuID)
			if gpuID == "" {
				continue
			}
			key := types.NamespacedName{Name: gpuID}
			if alloc == nil || (alloc.Isolation != tfv1.IsolationModeShared &&
				alloc.Isolation != tfv1.IsolationModeSoft &&
				alloc.Isolation != tfv1.IsolationModeHard) {
				modeConflicts[key] = true
				continue
			}
			if previous := recoveredModes[key]; previous != "" && previous != alloc.Isolation {
				modeConflicts[key] = true
				continue
			}
			recoveredModes[key] = alloc.Isolation
		}
	}
	return recoveredModes, modeConflicts
}

func (s *GpuAllocator) startWorkerCleanUpChecker() {
	ticker := time.NewTicker(CleanUpCheckInterval)
	for {
		select {
		case <-ticker.C:
			// Collect candidates under RLock to avoid data race on map iteration
			type deallocCandidate struct {
				workloadNameNs tfv1.NameNamespace
				gpuNames       []string
				podMeta        metav1.ObjectMeta
			}
			var candidates []deallocCandidate

			s.storeMutex.RLock()
			for _, allocRequest := range s.uniqueAllocation {
				if allocRequest.PodMeta.Name == "" {
					continue
				}
				candidates = append(candidates, deallocCandidate{
					workloadNameNs: allocRequest.WorkloadNameNamespace,
					gpuNames:       allocRequest.GPUNames,
					podMeta:        allocRequest.PodMeta,
				})
			}
			totalWorkers := len(s.uniqueAllocation)
			s.storeMutex.RUnlock()

			cleaned := 0
			for _, c := range candidates {
				pod := &v1.Pod{}
				err := s.Get(s.ctx, types.NamespacedName{Namespace: c.podMeta.Namespace, Name: c.podMeta.Name}, pod)
				if errors.IsNotFound(err) {
					log.FromContext(s.ctx).Info("Pod has been deleted, deallocate GPU", "pod", c.podMeta.Name, "namespace", c.podMeta.Namespace)
					s.Dealloc(c.workloadNameNs, c.gpuNames, c.podMeta)
					metrics.RemoveGPUAllocationMetrics(c.podMeta.Name)
					metrics.RemoveWorkerMetrics(c.podMeta.Name, time.Now())
					cleaned++
				}
			}

			// Sweep stale assumed allocations whose scheduling cycle never
			// reached PreBind (e.g. pod deleted between Reserve and PreBind
			// without Unreserve being called). Without this, assumed quota
			// would slowly inflate over an operator's lifetime.
			s.storeMutex.Lock()
			sweptAssumed := s.sweepStaleAssumedAllocationsLocked(time.Now())
			s.storeMutex.Unlock()

			log.FromContext(s.ctx).Info("GPU allocation cleaned up check completed",
				"total workers", totalWorkers, "backup cleaner cleaned", cleaned,
				"stale assumed swept", sweptAssumed)
		case <-s.ctx.Done():
			return
		}
	}
}

func addRunningApp(ctx context.Context, gpu *tfv1.GPU, allocRequest *tfv1.AllocRequest) {
	workloadNameNamespace := allocRequest.WorkloadNameNamespace
	if gpu == nil {
		log.FromContext(ctx).Info("[Warning] GPU is nil, skip adding running app", "workload", workloadNameNamespace.Name, "namespace", workloadNameNamespace.Namespace)
		return
	}
	if gpu.Status.RunningApps == nil {
		gpu.Status.RunningApps = []*tfv1.RunningAppDetail{}
	}

	item, found := lo.Find(gpu.Status.RunningApps, func(app *tfv1.RunningAppDetail) bool {
		return app.Name == workloadNameNamespace.Name && app.Namespace == workloadNameNamespace.Namespace
	})

	if found {
		item.Count++
		item.Pods = append(item.Pods, &tfv1.PodGPUInfo{
			Name:      allocRequest.PodMeta.Name,
			Namespace: allocRequest.PodMeta.Namespace,
			UID:       string(allocRequest.PodMeta.UID),
			Requests:  allocRequest.Request,
			Limits:    allocRequest.Limit,
			QoS:       allocRequest.QoS,
		})
	} else {
		gpu.Status.RunningApps = append(gpu.Status.RunningApps, &tfv1.RunningAppDetail{
			Name:      workloadNameNamespace.Name,
			Namespace: workloadNameNamespace.Namespace,
			Count:     1,
			Pods: []*tfv1.PodGPUInfo{
				{
					Name:      allocRequest.PodMeta.Name,
					Namespace: allocRequest.PodMeta.Namespace,
					UID:       string(allocRequest.PodMeta.UID),
					Requests:  allocRequest.Request,
					Limits:    allocRequest.Limit,
				},
			},
		})
	}
}

func removeRunningApp(ctx context.Context, gpu *tfv1.GPU, allocRequest *tfv1.AllocRequest) {
	workloadNameNamespace := allocRequest.WorkloadNameNamespace
	item, found := lo.Find(gpu.Status.RunningApps, func(app *tfv1.RunningAppDetail) bool {
		return app.Name == workloadNameNamespace.Name && app.Namespace == workloadNameNamespace.Namespace
	})
	if found {
		item.Count--
		if item.Count == 0 {
			// scale down to zero, not running any more
			gpu.Status.RunningApps = lo.Filter(gpu.Status.RunningApps, func(app *tfv1.RunningAppDetail, _ int) bool {
				return app.Name != workloadNameNamespace.Name || app.Namespace != workloadNameNamespace.Namespace
			})
		} else {
			item.Pods = lo.Filter(item.Pods, func(pod *tfv1.PodGPUInfo, _ int) bool {
				return pod.UID != string(allocRequest.PodMeta.UID)
			})
		}
	} else {
		// Common false positive: the GPU CR's RunningApps was cleared (e.g. by a
		// hypervisor restart) while the allocation entry survived in memory. In
		// that case there's nothing to remove from RunningApps and that's fine.
		// True "deallocation twice" would have been blocked earlier by the
		// uniqueDeallocation guard in Dealloc.
		log.FromContext(ctx).V(1).Info("running-app entry not present on GPU at dealloc time; likely GPU CR was reset between Reserve and Dealloc",
			"gpu", gpu.Name,
			"workloadNamespace", workloadNameNamespace.Namespace,
			"workloadName", workloadNameNamespace.Name)
	}
}

// bindPartition handles partition allocation for a single GPU in partitioned mode
func (s *GpuAllocator) bindPartition(gpu *tfv1.GPU, req *tfv1.AllocRequest, selectedGPU string) error {
	// Verify template exists in global config for this GPU model (locked accessor).
	templateConfigs, hasTemplates := GetPartitionTemplates(gpu.Status.GPUModel)
	if !hasTemplates {
		return fmt.Errorf("no partition templates configured for GPU model %s", gpu.Status.GPUModel)
	}
	resolvedTemplateID, templateInfo, templateExists := resolvePartitionTemplate(templateConfigs, req.PartitionTemplateID)
	if !templateExists {
		return fmt.Errorf("partition template %s not found in config for GPU model %s", req.PartitionTemplateID, gpu.Status.GPUModel)
	}
	req.PartitionTemplateID = resolvedTemplateID

	// Calculate partition resource usage from config (no overhead)
	partitionTflops, partitionVram, err := CalculatePartitionResourceUsage(gpu.Status.Capacity.Tflops, gpu.Status.GPUModel, req.PartitionTemplateID)
	if err != nil {
		return fmt.Errorf("failed to get partition template info for GPU %s template %s: %w", selectedGPU, req.PartitionTemplateID, err)
	}

	// Check availability for partition resources
	if gpu.Status.Available.Tflops.Cmp(partitionTflops) < 0 {
		return fmt.Errorf("GPU %s insufficient TFLOPs for partition: available %s, required %s",
			selectedGPU, gpu.Status.Available.Tflops.String(), partitionTflops.String())
	}
	if gpu.Status.Available.Vram.Cmp(partitionVram) < 0 {
		return fmt.Errorf("GPU %s insufficient VRAM for partition: available %s, required %s",
			selectedGPU, gpu.Status.Available.Vram.String(), partitionVram.String())
	}

	// Subtract partition resources (no overhead)
	gpu.Status.Available.Tflops.Sub(partitionTflops)
	gpu.Status.Available.Vram.Sub(partitionVram)

	// Initialize AllocatedPartitions map if needed
	if gpu.Status.AllocatedPartitions == nil {
		gpu.Status.AllocatedPartitions = make(map[string]tfv1.AllocatedPartition)
	}

	// Use vendor-specific strategy to allocate slot/isolation group
	gpuConfig := getGpuConfigFromMaps(gpu.Status.GPUModel)
	strategy := GetPartitionStrategy(gpu.Status.Vendor)
	isolationGroupID, slotStart, slotEnd, err := strategy.AllocateSlot(gpu, templateInfo, gpuConfig)
	if err != nil {
		// Rollback resource subtraction
		gpu.Status.Available.Tflops.Add(partitionTflops)
		gpu.Status.Available.Vram.Add(partitionVram)
		return fmt.Errorf("failed to allocate slot for GPU %s template %s: %w", selectedGPU, req.PartitionTemplateID, err)
	}

	// Store partition allocation info using podUID as key
	podUID := string(req.PodMeta.UID)
	gpu.Status.AllocatedPartitions[podUID] = tfv1.AllocatedPartition{
		TemplateID:         req.PartitionTemplateID,
		PodUID:             podUID,
		PodName:            req.PodMeta.Name,
		Namespace:          req.PodMeta.Namespace,
		AllocatedAt:        metav1.Now(),
		AllocatedSlotStart: slotStart,
		AllocatedSlotEnd:   slotEnd,
		IsolationGroupID:   isolationGroupID,
	}

	log.FromContext(s.ctx).Info("Allocated partition on GPU",
		"gpu", selectedGPU,
		"template", req.PartitionTemplateID,
		"podUID", podUID,
		"vendor", gpu.Status.Vendor,
		"isolationGroupID", isolationGroupID,
		"slotStart", slotStart,
		"slotEnd", slotEnd)
	return nil
}

// deallocPartition handles partition deallocation for a single GPU in partitioned mode.
// Callers guarantee request.PartitionTemplateID is non-empty, so we always compute the
// release amount from the request's template — symmetric with the allocation path.
// In partitioned mode req.Request.Tflops/Vram are typically zero (resources are fixed
// by the template), so falling back to them would permanently shrink Available.
func (s *GpuAllocator) deallocPartition(storeGPU *tfv1.GPU, request *tfv1.AllocRequest, gpu string) {
	logger := log.FromContext(s.ctx)
	podUID := string(request.PodMeta.UID)

	partitionTflops, partitionVram, err := CalculatePartitionResourceUsage(
		storeGPU.Status.Capacity.Tflops, storeGPU.Status.GPUModel, request.PartitionTemplateID)
	if err != nil {
		// Template no longer in config (upgrade removed/renamed it). Skip the
		// Available restore — the reconcile loop will rebuild Available from
		// actual worker state. Still drop the in-memory partition entry so it
		// doesn't linger.
		logger.Info("[WARNING] partition template not in config at dealloc; skipping Available restore (will be reconciled)",
			"gpu", gpu, "template", request.PartitionTemplateID, "error", err)
		if storeGPU.Status.AllocatedPartitions != nil {
			delete(storeGPU.Status.AllocatedPartitions, podUID)
		}
		return
	}

	storeGPU.Status.Available.Tflops.Add(partitionTflops)
	storeGPU.Status.Available.Vram.Add(partitionVram)
	if storeGPU.Status.AllocatedPartitions != nil {
		delete(storeGPU.Status.AllocatedPartitions, podUID)
	}
	logger.Info("Removed partition allocation",
		"gpu", gpu,
		"podUID", podUID,
		"template", request.PartitionTemplateID)
}
func (s *GpuAllocator) ComposeAllocationRequest(pod *v1.Pod) (*tfv1.AllocRequest, string, error) {
	// allow Pods with no requests/limits to use TensorFusion, Pod webhook will ensure at least one request/limit is set
	gpuRequestResource, err := utils.GetGPUResource(pod, true)
	if err != nil {
		log.FromContext(s.ctx).Error(err, "Invalid gpu request annotation", "pod", pod.Name, "namespace", pod.Namespace)
	}
	gpuLimitResource, err := utils.GetGPUResource(pod, false)
	if err != nil {
		log.FromContext(s.ctx).Error(err, "Invalid gpu limit annotation", "pod", pod.Name, "namespace", pod.Namespace)
	}

	count := 1
	if gpuCountStr, exists := pod.Annotations[constants.GpuCountAnnotation]; exists {
		count, err = strconv.Atoi(gpuCountStr)
		if err != nil {
			return &tfv1.AllocRequest{}, "invalid gpu count annotation", err
		}
	}
	// Reject negative / zero / absurdly large values: -1 cast to uint is huge,
	// 0 is a no-op downstream does not handle.
	if count < 1 || count > MaxGPUCounterPerAllocation {
		return &tfv1.AllocRequest{}, "invalid gpu count annotation",
			fmt.Errorf("gpu count %d out of range [1, %d]", count, MaxGPUCounterPerAllocation)
	}

	qosLevel := tfv1.QoSLevel(pod.Annotations[constants.QoSLevelAnnotation])
	if qosLevel == "" {
		qosLevel = tfv1.QoSMedium
	}

	gpuVendor := pod.Annotations[constants.GpuVendorAnnotation]

	gpuIndices, hasError := utils.ParseIndicesAnnotation(pod.Annotations[constants.GpuIndicesAnnotation])
	if hasError {
		return &tfv1.AllocRequest{}, "invalid gpu-indices annotation",
			fmt.Errorf("can not parse gpu indices annotation")
	}

	// Mirror utils.ComposeAllocationRequest so allocator recovery (reconcileAllocationState,
	// defrag) preserves the partitioned-mode semantics encoded on worker pods. Without
	// these fields, existing partition workers are rebuilt as non-partitioned allocations
	// and capacity is recomputed from request resources instead of the partition template.
	isolationMode := tfv1.IsolationModeType(pod.Annotations[constants.IsolationModeAnnotation])
	if isolationMode == "" {
		isolationMode = tfv1.IsolationModeSoft
	}

	allocRequest := tfv1.AllocRequest{
		PoolName: pod.Annotations[constants.GpuPoolKey],
		Request:  gpuRequestResource,
		Limit:    gpuLimitResource,

		Count:      uint(count),
		GPUModel:   pod.Annotations[constants.GPUModelAnnotation],
		GPUIndices: gpuIndices,
		GPUVendor:  gpuVendor,
		Isolation:  isolationMode,
		WorkloadNameNamespace: tfv1.NameNamespace{
			Name:      pod.Labels[constants.WorkloadKey],
			Namespace: pod.Namespace,
		},
		PodMeta: pod.ObjectMeta,
		QoS:     qosLevel,
	}

	if allocRequest.Isolation == tfv1.IsolationModePartitioned {
		if partitionTemplateID, ok := pod.Annotations[constants.PartitionTemplateIDAnnotation]; ok && partitionTemplateID != "" {
			allocRequest.PartitionTemplateID = partitionTemplateID
		}
	}

	// for already allocated workers, set the GPU device IDs for further scaling and retrieval
	if gpuIdStr, exists := pod.Annotations[constants.GPUDeviceIDsAnnotation]; exists {
		gpuIds := strings.SplitSeq(gpuIdStr, ",")
		allocRequest.GPUNames = slices.Collect(gpuIds)
	}

	return &allocRequest, "", nil
}

func (s *GpuAllocator) addAllocationMap(gpuNodeName string, podMeta metav1.ObjectMeta) {
	if _, exists := s.nodeWorkerStore[gpuNodeName]; !exists {
		s.nodeWorkerStore[gpuNodeName] = make(map[types.NamespacedName]struct{}, 4)
	}
	workerPodKey := types.NamespacedName{Namespace: podMeta.Namespace, Name: podMeta.Name}
	s.nodeWorkerStore[gpuNodeName][workerPodKey] = struct{}{}
}

func (s *GpuAllocator) getPlacementMode(ctx context.Context, poolName string) tfv1.PlacementMode {
	pool := &tfv1.GPUPool{}
	if err := s.Get(ctx, client.ObjectKey{Name: poolName}, pool); err != nil {
		// if failed to get pool, default to compact first
		return tfv1.PlacementModeNodeCompactGPULowLoad
	}

	if pool.Spec.SchedulingConfigTemplate == nil || *pool.Spec.SchedulingConfigTemplate == "" {
		return tfv1.PlacementModeNodeCompactGPULowLoad
	}

	// get scheduling config template
	schedulingConfigTemplate := &tfv1.SchedulingConfigTemplate{}
	if err := s.Get(ctx, client.ObjectKey{Name: *pool.Spec.SchedulingConfigTemplate}, schedulingConfigTemplate); err != nil {
		// if failed to get scheduling config template, default to compact first
		return tfv1.PlacementModeNodeCompactGPULowLoad
	}
	return schedulingConfigTemplate.Spec.Placement.Mode
}

// normalize score to [0, 100]
func normalizeScore(cfg *config.GPUFitConfig, vramScore, tflopsScore float64) int {
	score := int(math.Round(vramScore*cfg.VramWeight + tflopsScore*cfg.TflopsWeight))
	if score < 0 {
		return 0
	}
	if score > 100 {
		return 100
	}
	return score
}
