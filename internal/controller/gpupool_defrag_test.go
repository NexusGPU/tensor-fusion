// Unit tests for GPUPool defrag helpers. These tests intentionally avoid
// envtest / ginkgo so they can run in isolation and fast (<1s). The full
// simulate-schedule loop is covered indirectly via the allocator's own
// suite and via the gpuresources Filter test in ../scheduler/gpuresources.
package controller

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator/filter"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/robfig/cron/v3"
	corev1 "k8s.io/api/core/v1"
	policyv1 "k8s.io/api/policy/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	clientgofake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/events"
	fwk "k8s.io/kube-scheduler/framework"
	k8sscheduler "k8s.io/kubernetes/pkg/scheduler"
	framework "k8s.io/kubernetes/pkg/scheduler/framework"
	ctrl "sigs.k8s.io/controller-runtime"
	ctrlclient "sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

// Keep the defrag adapter synchronized with the scheduler vendor patch. This
// is a compile-time contract test: a Kubernetes scheduler API change must
// update both the patch and schedulerFitPodAPI together.
var _ schedulerFitPodAPI = (*k8sscheduler.Scheduler)(nil)

func TestSchedulerVendorPatchSatisfiesDefragContract(t *testing.T) {
	if _, ok := any(&k8sscheduler.Scheduler{}).(schedulerFitPodAPI); !ok {
		t.Fatal("scheduler vendor patch does not satisfy the defrag contract")
	}
}

// ---- parseDefragMaxDuration / cron base guard --------------------------

type infoLogger struct{ messages []string }

func (l *infoLogger) Info(msg string, _ ...any) { l.messages = append(l.messages, msg) }

func TestParseDefragMaxDuration(t *testing.T) {
	cases := []struct {
		name  string
		raw   string
		want  time.Duration
		hints []string
	}{
		{"empty falls back to default", "", defaultDefragMaxDuration, nil},
		{"invalid falls back to default", "not-a-duration", defaultDefragMaxDuration, []string{"invalid defrag maxDuration"}},
		{"zero falls back to default", "0s", defaultDefragMaxDuration, []string{"invalid defrag maxDuration"}},
		{"valid is honored", "45m", 45 * time.Minute, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			lg := &infoLogger{}
			got := parseDefragMaxDuration(tc.raw, lg)
			if got != tc.want {
				t.Fatalf("got %v want %v", got, tc.want)
			}
			if len(tc.hints) > 0 && len(lg.messages) == 0 {
				t.Fatalf("expected fallback log; got none")
			}
		})
	}
}

func TestParseDefragMarkerTTL(t *testing.T) {
	cases := []struct {
		name        string
		raw         string
		defaultTTL  time.Duration
		want        time.Duration
		expectHints bool
	}{
		// Empty + each field's default. The two defaults are deliberately
		// asymmetric: evicted-pod defaults to "infinite" so a stuck marker
		// keeps blocking; source-node keeps a 30m safety net.
		{"empty falls back to evicted-pod default (infinite)", "", defaultDefragEvictedPodMarkerTTL, defragMarkerTTLInfinite, false},
		{"empty falls back to source-node default (30m)", "", defaultDefragSourceNodeMarkerTTL, 30 * time.Minute, false},

		// "never" keyword (case + whitespace tolerant) is the explicit way
		// to opt out of expiry per-field, regardless of the default.
		{"never lowercase", "never", defaultDefragSourceNodeMarkerTTL, defragMarkerTTLInfinite, false},
		{"NEVER uppercase", "NEVER", defaultDefragSourceNodeMarkerTTL, defragMarkerTTLInfinite, false},
		{"Never with surrounding whitespace", "  Never\t", defaultDefragSourceNodeMarkerTTL, defragMarkerTTLInfinite, false},

		// Positive durations are honored as-is.
		{"valid duration is honored", "45m", defaultDefragSourceNodeMarkerTTL, 45 * time.Minute, false},

		// Invalid / non-positive falls back to the supplied default and logs.
		{"unparseable falls back to default", "not-a-duration", 30 * time.Minute, 30 * time.Minute, true},
		{"zero falls back to default", "0s", 30 * time.Minute, 30 * time.Minute, true},
		{"negative falls back to default", "-5m", 30 * time.Minute, 30 * time.Minute, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			lg := &infoLogger{}
			got := parseDefragMarkerTTL(tc.raw, "fieldX", tc.defaultTTL, lg)
			if got != tc.want {
				t.Fatalf("got %v want %v", got, tc.want)
			}
			if tc.expectHints && len(lg.messages) == 0 {
				t.Fatalf("expected fallback log; got none")
			}
			if !tc.expectHints && len(lg.messages) != 0 {
				t.Fatalf("did not expect fallback log; got %v", lg.messages)
			}
		})
	}
}

func TestSelectDefragCampaign_StaleAnchorUsesCurrentWindow(t *testing.T) {
	parser := cron.NewParser(cron.Minute | cron.Hour | cron.Dom | cron.Month | cron.Dow)
	schedule, err := parser.Parse("* * * * *")
	if err != nil {
		t.Fatalf("parse schedule: %v", err)
	}
	now := time.Now()
	staleAnchor := now.Add(-24 * time.Hour)

	decision := selectDefragCampaign(schedule, staleAnchor, now, 10*time.Minute)
	if !decision.due {
		t.Fatalf("expected a due current-window campaign, got %+v", decision)
	}
	if decision.skipMissed {
		t.Fatalf("expected current-window campaign, got missed-window skip %+v", decision)
	}
	if decision.start.Before(now.Add(-2 * time.Minute)) {
		t.Fatalf("campaign advanced only one stale tick, got %s from stale %s", decision.start, staleAnchor)
	}
	if decision.start.After(time.Now()) {
		t.Fatalf("campaign must not advance into the future, got %s", decision.start)
	}
}

// ---- countPoolGPUUsage -------------------------------------------------

func gpuWithUsage(name, pool string, avTflops, avVram string, usedBy tfv1.UsedBySystem) *tfv1.GPU {
	return &tfv1.GPU{
		ObjectMeta: metav1.ObjectMeta{
			Name: name,
			Labels: map[string]string{
				constants.GpuPoolKey: pool,
			},
		},
		Status: tfv1.GPUStatus{
			UsedBy:   usedBy,
			Capacity: &tfv1.Resource{Tflops: resource.MustParse("100"), Vram: resource.MustParse("10Gi")},
			Available: &tfv1.Resource{
				Tflops: resource.MustParse(avTflops),
				Vram:   resource.MustParse(avVram),
			},
		},
	}
}

func TestCountPoolGPUUsage(t *testing.T) {
	const pool = "pool-a"
	// 5 GPUs on the same node, different states.
	gpus := map[string]*tfv1.GPU{
		// Fully free -- counted in total but not in used.
		"free": gpuWithUsage("free", pool, "100", "10Gi", tfv1.UsedByTensorFusion),
		// Partially used by Tflops.
		"partial-tf": gpuWithUsage("partial-tf", pool, "50", "10Gi", tfv1.UsedByTensorFusion),
		// Partially used by VRAM.
		"partial-vram": gpuWithUsage("partial-vram", pool, "100", "5Gi", tfv1.UsedByTensorFusion),
		// Non-TF tenant GPU; excluded from both total and used.
		"non-tf": gpuWithUsage("non-tf", pool, "10", "1Gi", tfv1.UsedBySystem("external")),
		// Different pool; excluded.
		"other-pool": gpuWithUsage("other-pool", "pool-b", "50", "5Gi", tfv1.UsedByTensorFusion),
	}

	total, used := countPoolGPUUsage(gpus, pool)
	if total != 3 {
		t.Fatalf("total=%d want 3", total)
	}
	if used != 2 {
		t.Fatalf("used=%d want 2", used)
	}

	// Empty input returns zero without panic.
	t0, u0 := countPoolGPUUsage(nil, pool)
	if t0 != 0 || u0 != 0 {
		t.Fatalf("nil map expected 0/0 got %d/%d", t0, u0)
	}
}

// ---- subtractGPURequest ------------------------------------------------

func TestSubtractGPURequest_RawTflops(t *testing.T) {
	gpu := gpuWithUsage("g", "p", "100", "10Gi", tfv1.UsedByTensorFusion)
	req := &tfv1.AllocRequest{
		Request: tfv1.Resource{
			Tflops: resource.MustParse("30"),
			Vram:   resource.MustParse("4Gi"),
		},
	}
	subtractGPURequest(gpu, req)
	if got := gpu.Status.Available.Tflops.String(); got != "70" {
		t.Fatalf("tflops after sub=%s want 70", got)
	}
	if got := gpu.Status.Available.Vram.String(); got != "6Gi" {
		t.Fatalf("vram after sub=%s want 6Gi", got)
	}
}

func TestSubtractGPURequest_ComputePercent(t *testing.T) {
	gpu := gpuWithUsage("g", "p", "100", "10Gi", tfv1.UsedByTensorFusion)
	// ComputePercent=40 on a 100-tflops capacity means 40 tflops consumed.
	cp := resource.MustParse("40")
	req := &tfv1.AllocRequest{
		Request: tfv1.Resource{
			ComputePercent: cp,
			Vram:           resource.MustParse("2Gi"),
		},
	}
	subtractGPURequest(gpu, req)
	// Quantity stringification preserves the original format, so compare via float.
	if v := gpu.Status.Available.Tflops.AsApproximateFloat64(); v != 60 {
		t.Fatalf("tflops after sub=%v want 60", v)
	}
	if got := gpu.Status.Available.Vram.String(); got != "8Gi" {
		t.Fatalf("vram after sub=%s want 8Gi", got)
	}
}

func TestSubtractGPURequest_SafelyIgnoresBadInput(t *testing.T) {
	// No panic on nil GPU / nil capacity / nil available.
	subtractGPURequest(nil, &tfv1.AllocRequest{})
	g := &tfv1.GPU{}
	subtractGPURequest(g, &tfv1.AllocRequest{})
}

func TestApplyGPUPlacementToBudgetTracksDynamicMode(t *testing.T) {
	gpu := gpuWithUsage("g", "p", "100", "10Gi", tfv1.UsedByTensorFusion)
	gpu.Status.IsolationPolicy = tfv1.IsolationModePolicyDynamic
	nb := &nodeBudget{gpus: map[string]*tfv1.GPU{gpu.Name: gpu}, totalGPUs: 1}
	req := &tfv1.AllocRequest{
		Isolation: tfv1.IsolationModeSoft,
		Request: tfv1.Resource{
			Tflops: resource.MustParse("30"),
			Vram:   resource.MustParse("2Gi"),
		},
	}

	applyGPUPlacementToBudget(nb, []*tfv1.GPU{{ObjectMeta: metav1.ObjectMeta{Name: gpu.Name}}}, req)
	if gpu.Status.ActiveIsolationMode != tfv1.IsolationModeSoft {
		t.Fatalf("active isolation mode = %q, want soft", gpu.Status.ActiveIsolationMode)
	}
	if nb.usedGPUs != 1 {
		t.Fatalf("used GPUs = %d, want 1", nb.usedGPUs)
	}
}

func TestSubtractGPURequestSharedConsumesWholeGPU(t *testing.T) {
	gpu := gpuWithUsage("g", "p", "100", "10Gi", tfv1.UsedByTensorFusion)
	subtractGPURequest(gpu, &tfv1.AllocRequest{
		Isolation: tfv1.IsolationModeShared,
		Request: tfv1.Resource{
			Tflops: resource.MustParse("10"),
			Vram:   resource.MustParse("1Gi"),
		},
	})
	if !gpu.Status.Available.Tflops.IsZero() || !gpu.Status.Available.Vram.IsZero() {
		t.Fatalf("shared placement did not consume the whole GPU: %#v", gpu.Status.Available)
	}
}

// ---- evictWorkerPods with fake clientset ------------------------------

const (
	testDefragNodeA         = "node-a"
	testEvictionSubresource = "eviction"
	testDefragNodeSource    = "node-source"
	testDefragNodeBuddy     = "node-buddy"
)

// Re-declared as var (not const) because constants.Domain is a var in main.
var (
	testDefragSourceNodeSinceAnnotation = constants.Domain + "/defrag-source-since"
	testDefragSourceNodePoolAnnotation  = constants.Domain + "/defrag-source-pool"
)

type errLogger struct{ infoCount, errCount int }

func (l *errLogger) Info(_ string, _ ...any)           { l.infoCount++ }
func (l *errLogger) Error(_ error, _ string, _ ...any) { l.errCount++ }

func newPod(name string) *corev1.Pod {
	return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "ns1", Name: name}}
}

func newReconcilerWithFake(client *clientgofake.Clientset) *GPUPoolCompactionReconciler {
	scheme := runtime.NewScheme()
	_ = corev1.AddToScheme(scheme)
	kubeClient := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}).
		Build()
	return &GPUPoolCompactionReconciler{
		Client:     kubeClient,
		Scheme:     scheme,
		KubeClient: client,
		// FakeRecorder so Eventf doesn't panic -- 16 is well over what a
		// single test will produce, otherwise Recorder.Eventf would block.
		Recorder: events.NewFakeRecorder(16),
	}
}

func TestEvictWorkerPods_AllSucceed(t *testing.T) {
	// Seed two pods so the fake can delete them through EvictV1.
	fakeClient := clientgofake.NewClientset(
		newPod("p1"),
		newPod("p2"),
	)
	r := newReconcilerWithFake(fakeClient)
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{newPod("p1"), newPod("p2")},
	}
	stats := &defragRunStats{}
	ok := r.evictWorkerPods(context.Background(), &tfv1.GPUPool{}, cand, stats, &errLogger{})
	if !ok {
		t.Fatalf("expected success")
	}
	if stats.EvictedPods != 2 {
		t.Fatalf("evictedPods=%d want 2", stats.EvictedPods)
	}
	if stats.EvictionFailures != 0 {
		t.Fatalf("evictionFailures=%d want 0", stats.EvictionFailures)
	}
}

func TestEvictWorkerPods_MarksEvictedPodLabel(t *testing.T) {
	p1 := newPod("p1")
	fakeClient := clientgofake.NewClientset(p1)
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		// Keep the pod object around so the controller must patch the
		// defrag marker after a successful eviction request.
		return true, nil, nil
	})
	r := newReconcilerWithFake(fakeClient)
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{p1},
	}
	stats := &defragRunStats{}

	if !r.evictWorkerPods(context.Background(), &tfv1.GPUPool{}, cand, stats, &errLogger{}) {
		t.Fatalf("expected eviction to succeed")
	}

	updated, err := fakeClient.CoreV1().Pods(p1.Namespace).Get(context.Background(), p1.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get patched pod: %v", err)
	}
	if updated.Labels[constants.DefragEvictedPodLabel] != constants.TrueStringValue {
		t.Fatalf("expected defrag evicted label, labels=%v", updated.Labels)
	}
}

func TestEvictWorkerPods_MarksSourceNodeBeforeEviction(t *testing.T) {
	p1 := newPod("p1")
	fakeClient := clientgofake.NewClientset(p1)
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		return true, nil, nil
	})
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	r, kubeClient := newDefragControllerTestReconciler(t, pool, node)
	r.KubeClient = fakeClient
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{p1},
	}
	stats := &defragRunStats{}

	if !r.evictWorkerPods(context.Background(), pool, cand, stats, &errLogger{}) {
		t.Fatalf("expected eviction to succeed")
	}

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get source node: %v", err)
	}
	if updated.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue {
		t.Fatalf("expected source node defrag label, labels=%v", updated.Labels)
	}
	if updated.Annotations[testDefragSourceNodePoolAnnotation] != pool.Name {
		t.Fatalf("expected source node pool annotation %q=%q, annotations=%v",
			testDefragSourceNodePoolAnnotation, pool.Name, updated.Annotations)
	}
	rawSince := updated.Annotations[testDefragSourceNodeSinceAnnotation]
	if rawSince == "" {
		t.Fatalf("expected source node since annotation %q, annotations=%v",
			testDefragSourceNodeSinceAnnotation, updated.Annotations)
	}
	if _, err := time.Parse(time.RFC3339, rawSince); err != nil {
		t.Fatalf("source node since annotation should be RFC3339, got %q: %v", rawSince, err)
	}
}

func TestEvictWorkerPods_LabelPatchFailureAborts(t *testing.T) {
	p1 := newPod("p1")
	fakeClient := clientgofake.NewClientset(p1)
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		return true, nil, nil
	})
	fakeClient.PrependReactor("patch", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("patch failed")
	})
	r := newReconcilerWithFake(fakeClient)
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{p1},
	}
	stats := &defragRunStats{}

	if r.evictWorkerPods(context.Background(), &tfv1.GPUPool{}, cand, stats, &errLogger{}) {
		t.Fatalf("expected label patch failure to abort")
	}
	if stats.EvictionFailures != 1 {
		t.Fatalf("evictionFailures=%d want 1", stats.EvictionFailures)
	}
}

func TestEvictWorkerPods_AbortsOnFirstFailure(t *testing.T) {
	fakeClient := clientgofake.NewClientset(
		newPod("p1"),
		newPod("p2"),
	)
	// Inject a 429 on the first eviction, before the clientset's default
	// handler runs. Subsequent evictions must not be attempted because
	// evictWorkerPods is supposed to abort the entire node.
	attempts := 0
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		attempts++
		return true, nil, apierrors.NewTooManyRequestsError("simulated PDB contention")
	})
	r := newReconcilerWithFake(fakeClient)
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{newPod("p1"), newPod("p2")},
	}
	stats := &defragRunStats{}
	el := &errLogger{}
	ok := r.evictWorkerPods(context.Background(), &tfv1.GPUPool{}, cand, stats, el)
	if ok {
		t.Fatalf("expected abort=false")
	}
	if stats.EvictionFailures != 1 {
		t.Fatalf("evictionFailures=%d want 1", stats.EvictionFailures)
	}
	if stats.EvictedPods != 0 {
		t.Fatalf("evictedPods=%d want 0 (abort before any success)", stats.EvictedPods)
	}
	if attempts != 1 {
		t.Fatalf("EvictV1 called %d times; expected abort after first failure", attempts)
	}
	if len(fakeClient.Actions()) == 0 {
		t.Fatalf("expected eviction attempt to be recorded")
	}
	if el.errCount == 0 {
		t.Fatalf("expected error log entry on failure")
	}
}

func TestCheckDefragPDBPreflight_BlockedPDBSkipsWholeNode(t *testing.T) {
	p1 := newPod("p1")
	p1.Labels = map[string]string{"app": "blocked"}
	p2 := newPod("p2")
	p2.Labels = map[string]string{"app": "free"}

	pdb := &policyv1.PodDisruptionBudget{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      "pdb-blocked",
		},
		Spec: policyv1.PodDisruptionBudgetSpec{
			Selector: &metav1.LabelSelector{
				MatchLabels: map[string]string{"app": "blocked"},
			},
		},
		Status: policyv1.PodDisruptionBudgetStatus{
			DisruptionsAllowed: 0,
		},
	}
	fakeClient := clientgofake.NewClientset(p1, p2, pdb)
	r := newReconcilerWithFake(fakeClient)
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{p1, p2},
	}

	blocked, reason, err := r.checkDefragPDBPreflight(context.Background(), cand)
	if err != nil {
		t.Fatalf("check PDB preflight: %v", err)
	}
	if !blocked {
		t.Fatalf("expected PDB to block node")
	}
	if !strings.Contains(reason, "pdb-blocked") || !strings.Contains(reason, "p1") {
		t.Fatalf("reason should identify blocking PDB and pod, got %q", reason)
	}
}

func TestCheckDefragPDBPreflight_AllowsNodeWhenDisruptionsAvailable(t *testing.T) {
	p1 := newPod("p1")
	p1.Labels = map[string]string{"app": "allowed"}

	pdb := &policyv1.PodDisruptionBudget{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      "pdb-allowed",
		},
		Spec: policyv1.PodDisruptionBudgetSpec{
			Selector: &metav1.LabelSelector{
				MatchLabels: map[string]string{"app": "allowed"},
			},
		},
		Status: policyv1.PodDisruptionBudgetStatus{
			DisruptionsAllowed: 1,
		},
	}
	fakeClient := clientgofake.NewClientset(p1, pdb)
	r := newReconcilerWithFake(fakeClient)
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{p1},
	}

	blocked, reason, err := r.checkDefragPDBPreflight(context.Background(), cand)
	if err != nil {
		t.Fatalf("check PDB preflight: %v", err)
	}
	if blocked {
		t.Fatalf("expected PDB to allow node, reason=%q", reason)
	}
}

func TestCheckDefragPDBPreflight_ListsPDBsOncePerNamespace(t *testing.T) {
	p1 := newPod("p1")
	p1.Labels = map[string]string{"app": "allowed"}
	p2 := newPod("p2")
	p2.Labels = map[string]string{"app": "allowed"}

	pdb := &policyv1.PodDisruptionBudget{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      "pdb-allowed",
		},
		Spec: policyv1.PodDisruptionBudgetSpec{
			Selector: &metav1.LabelSelector{
				MatchLabels: map[string]string{"app": "allowed"},
			},
		},
		Status: policyv1.PodDisruptionBudgetStatus{
			DisruptionsAllowed: 2,
		},
	}
	directClient := clientgofake.NewClientset(p1, p2, pdb)
	r := newReconcilerWithFake(directClient)
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{p1, p2},
	}

	blocked, reason, err := r.checkDefragPDBPreflight(context.Background(), cand)
	if err != nil {
		t.Fatalf("check PDB preflight: %v", err)
	}
	if blocked {
		t.Fatalf("expected PDB to allow node, reason=%q", reason)
	}
	listActions := 0
	for _, action := range directClient.Actions() {
		if action.GetVerb() == "list" && action.GetResource().Resource == "poddisruptionbudgets" {
			listActions++
		}
	}
	if listActions != 1 {
		t.Fatalf("expected one PDB list for namespace, got %d actions=%v", listActions, directClient.Actions())
	}
}

func TestEvictWorkerPods_NotFoundCountsAsSuccess(t *testing.T) {
	fakeClient := clientgofake.NewClientset()
	// No seeded pods, so every EvictV1 resolves to NotFound, which the
	// fake clientset synthesizes by default. But the eviction subresource
	// short-circuits in the fake to a plain action Invoke; inject NotFound
	// explicitly to match the path we actually hit in production.
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		return true, nil, apierrors.NewNotFound(schema.GroupResource{Resource: "pods"}, "gone")
	})
	r := newReconcilerWithFake(fakeClient)
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{newPod("gone")},
	}
	stats := &defragRunStats{}
	ok := r.evictWorkerPods(context.Background(), &tfv1.GPUPool{}, cand, stats, &errLogger{})
	if !ok {
		t.Fatalf("NotFound should not abort; got abort")
	}
	if stats.EvictedPods != 1 {
		t.Fatalf("evictedPods=%d want 1 (NotFound counts as success)", stats.EvictedPods)
	}
}

func TestEvictWorkerPods_HonorsCtxDeadline(t *testing.T) {
	fakeClient := clientgofake.NewClientset(newPod("p1"))
	r := newReconcilerWithFake(fakeClient)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{newPod("p1")},
	}
	stats := &defragRunStats{}
	if r.evictWorkerPods(ctx, &tfv1.GPUPool{}, cand, stats, &errLogger{}) {
		t.Fatalf("expected ctx-done abort")
	}
	if !stats.DeadlineExceeded {
		t.Fatalf("stats.DeadlineExceeded not set")
	}
}

// ---- getDefragConfig guard ---------------------------------------------

func TestGetDefragConfig(t *testing.T) {
	// nil NodeManagerConfig
	if getDefragConfig(&tfv1.GPUPool{}) != nil {
		t.Fatalf("nil node manager config should return nil")
	}
	// nil NodeCompaction
	p := &tfv1.GPUPool{}
	p.Spec.NodeManagerConfig = &tfv1.NodeManagerConfig{}
	if getDefragConfig(p) != nil {
		t.Fatalf("nil NodeCompaction should return nil")
	}
	// NodeCompaction with nil Defrag
	p.Spec.NodeManagerConfig.NodeCompaction = &tfv1.NodeCompaction{}
	if getDefragConfig(p) != nil {
		t.Fatalf("nil Defrag should return nil")
	}
	// Wired Defrag is returned as-is.
	cfg := &tfv1.NodeDefragConfig{Enabled: true, Schedule: "0 3 * * *", Timezone: "UTC"}
	p.Spec.NodeManagerConfig.NodeCompaction.Defrag = cfg
	got := getDefragConfig(p)
	if got != cfg {
		t.Fatalf("expected same pointer back, got %+v", got)
	}
}

func TestCollectDefragCandidates_SkipsFreshWorkerPods(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	freshWorker := newDefragWorkerPod("worker-fresh", testDefragNodeA, now.Add(-10*time.Minute))
	objects := []ctrlclient.Object{pool, node, gpuNode, freshWorker} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 0 {
		t.Fatalf("fresh worker pod should make node ineligible, got %d candidates", len(candidates))
	}
}

func TestCollectDefragCandidates_IncludesOldWorkerPods(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	oldWorker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-31*time.Minute))
	objects := []ctrlclient.Object{pool, node, gpuNode, oldWorker} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 1 {
		t.Fatalf("old worker pod should be eligible, got %d candidates", len(candidates))
	}
	if candidates[0].nodeName != testDefragNodeA {
		t.Fatalf("candidate node=%q want node-a", candidates[0].nodeName)
	}
}

func TestCollectDefragCandidates_SkipsNodeWithMissingPDB(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	oldWorker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-2*time.Hour))
	objects := []ctrlclient.Object{pool, node, gpuNode, oldWorker} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	// Default helper already injects an empty fake clientset. With no PDB
	// in ns1, the worker is uncovered so the node must be filtered out.
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	stats := &defragRunStats{}
	candidates, err := r.collectDefragCandidates(context.Background(), pool, stats)
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 0 {
		t.Fatalf("node with uncovered worker pod must not be a candidate, got %d", len(candidates))
	}
	if stats.MissingPDBNodes != 1 {
		t.Fatalf("MissingPDBNodes=%d want 1", stats.MissingPDBNodes)
	}
	assertWarningEvent(t, r.Recorder, defragEventSkipMissingPDB, "no PodDisruptionBudget")
}

func TestCollectDefragCandidates_SkipsNodeWhenPDBSelectorIsEmpty(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	oldWorker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-2*time.Hour))
	emptySelectorPDB := &policyv1.PodDisruptionBudget{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      "pdb-empty",
		},
		Spec: policyv1.PodDisruptionBudgetSpec{
			// Empty selector intentionally: must NOT count as coverage.
			Selector: &metav1.LabelSelector{},
		},
		Status: policyv1.PodDisruptionBudgetStatus{
			DisruptionsAllowed: 1,
		},
	}
	objects := []ctrlclient.Object{pool, node, gpuNode, oldWorker} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(emptySelectorPDB)
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	stats := &defragRunStats{}
	candidates, err := r.collectDefragCandidates(context.Background(), pool, stats)
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 0 {
		t.Fatalf("empty-selector PDB must not count as coverage, got %d candidates", len(candidates))
	}
	if stats.MissingPDBNodes != 1 {
		t.Fatalf("MissingPDBNodes=%d want 1", stats.MissingPDBNodes)
	}
	assertWarningEvent(t, r.Recorder, defragEventSkipMissingPDB, "no PodDisruptionBudget")
}

func TestCollectDefragCandidates_AllowsNodeCoveredByPDB(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	oldWorker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-2*time.Hour))
	objects := []ctrlclient.Object{pool, node, gpuNode, oldWorker} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	stats := &defragRunStats{}
	candidates, err := r.collectDefragCandidates(context.Background(), pool, stats)
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 1 || candidates[0].nodeName != testDefragNodeA {
		t.Fatalf("node covered by PDB should be a candidate, got %+v", candidates)
	}
	if stats.MissingPDBNodes != 0 {
		t.Fatalf("MissingPDBNodes=%d want 0", stats.MissingPDBNodes)
	}
	assertNoEvent(t, r.Recorder, defragEventSkipMissingPDB)
}

func TestCollectDefragCandidates_SkipsNodeWithNativeGPUPod(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	oldWorker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-2*time.Hour))
	nativePod := newNativeGPUPod("native-nvidia", testDefragNodeA, corev1.ResourceName("nvidia.com/gpu"), false)
	objects := []ctrlclient.Object{pool, node, gpuNode, oldWorker, nativePod} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 0 {
		t.Fatalf("native GPU pod on node should disqualify it, got %d candidates", len(candidates))
	}
}

func TestCollectDefragCandidates_SkipsNodeWithAMDGPUPod(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	oldWorker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-2*time.Hour))
	amdPod := newNativeGPUPod("native-amd", testDefragNodeA, corev1.ResourceName("amd.com/gpu"), false)
	objects := []ctrlclient.Object{pool, node, gpuNode, oldWorker, amdPod} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 0 {
		t.Fatalf("amd.com/gpu pod on node should disqualify it, got %d candidates", len(candidates))
	}
}

func TestCollectDefragCandidates_AllowsNodeWithNonGPUSidecarPod(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	oldWorker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-2*time.Hour))
	// Sidecar requests no GPU at all; the new filter must not catch it.
	sidecar := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      "sidecar-no-gpu",
			UID:       types.UID("sidecar-no-gpu-uid"),
		},
		Spec: corev1.PodSpec{
			NodeName: testDefragNodeA,
			Containers: []corev1.Container{{
				Name:  "main",
				Image: "sidecar:test",
				Resources: corev1.ResourceRequirements{
					Requests: corev1.ResourceList{
						corev1.ResourceCPU:    resource.MustParse("100m"),
						corev1.ResourceMemory: resource.MustParse("128Mi"),
					},
				},
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}
	objects := []ctrlclient.Object{pool, node, gpuNode, oldWorker, sidecar} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 1 || candidates[0].nodeName != testDefragNodeA {
		t.Fatalf("non-GPU sidecar must not disqualify the node, got %+v", candidates)
	}
}

func TestCollectDefragCandidates_AllowsNodeWhenOnlyTFWorkerOwnsGPURequest(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	// A TF worker that *also* declared native GPU resources must not
	// trigger the native-GPU skip; the filter only targets non-TF pods.
	worker := newDefragWorkerPod("worker-with-native-decl", testDefragNodeA, now.Add(-2*time.Hour))
	worker.Spec.Containers[0].Resources = corev1.ResourceRequirements{
		Requests: corev1.ResourceList{
			corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("1"),
		},
	}
	objects := []ctrlclient.Object{pool, node, gpuNode, worker} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 1 || candidates[0].nodeName != testDefragNodeA {
		t.Fatalf("TF worker with native GPU decl must not be treated as native pod, got %+v", candidates)
	}
}

func TestCollectDefragCandidates_AllowsNodeWhenNativeGPUPodIsTerminating(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	oldWorker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-2*time.Hour))
	terminating := newNativeGPUPod("native-terminating", testDefragNodeA, corev1.ResourceName("nvidia.com/gpu"), false)
	deletionTime := metav1.NewTime(now.Add(-1 * time.Minute))
	terminating.DeletionTimestamp = &deletionTime
	terminating.Finalizers = []string{"defrag-test/keep"}
	objects := []ctrlclient.Object{pool, node, gpuNode, oldWorker, terminating} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 1 || candidates[0].nodeName != testDefragNodeA {
		t.Fatalf("terminating native GPU pod must not block defrag, got %+v", candidates)
	}
}

func TestCloneAsUnscheduledWorker_ClearsAssignedGPUState(t *testing.T) {
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      "worker-1",
			Annotations: map[string]string{
				constants.GPUDeviceIDsAnnotation:  "gpu-source",
				constants.ContainerGPUsAnnotation: `{"tensorfusion-worker":["gpu-source"]}`,
				constants.GpuCountAnnotation:      "1",
				constants.GpuPoolKey:              "pool-a",
			},
		},
		Spec: corev1.PodSpec{
			NodeName: "source-node",
		},
		Status: corev1.PodStatus{
			NominatedNodeName: "source-node",
		},
	}

	got := cloneAsUnscheduledWorker(pod)

	if got == pod {
		t.Fatalf("expected a deep copy, got original pointer")
	}
	if got.Spec.NodeName != "" {
		t.Fatalf("Spec.NodeName=%q, want empty for simulation", got.Spec.NodeName)
	}
	if got.Status.NominatedNodeName != "" {
		t.Fatalf("Status.NominatedNodeName=%q, want empty for simulation", got.Status.NominatedNodeName)
	}
	if _, exists := got.Annotations[constants.GPUDeviceIDsAnnotation]; exists {
		t.Fatalf("assigned GPU ids annotation should be cleared: %+v", got.Annotations)
	}
	if _, exists := got.Annotations[constants.ContainerGPUsAnnotation]; exists {
		t.Fatalf("container GPU assignment annotation should be cleared: %+v", got.Annotations)
	}
	if got.Annotations[constants.GpuCountAnnotation] != "1" {
		t.Fatalf("gpu count request annotation was not preserved: %+v", got.Annotations)
	}
	if pod.Annotations[constants.GPUDeviceIDsAnnotation] == "" {
		t.Fatalf("original pod annotations were mutated")
	}
}

func TestFitsVirtualNodeAllocatable_RejectsOversubscribedCPU(t *testing.T) {
	nodeInfo := newFrameworkNodeInfo(
		"node-b",
		nil,
		corev1.ResourceList{
			corev1.ResourceCPU:    resource.MustParse("2"),
			corev1.ResourceMemory: resource.MustParse("8Gi"),
			corev1.ResourcePods:   resource.MustParse("4"),
		},
	)
	firstPod := newSchedulerTestPod("worker-1")
	firstPodInfo, _ := framework.NewPodInfo(firstPod)
	nodeInfo.AddPodInfo(firstPodInfo)

	secondPod := newSchedulerTestPod("worker-2")
	secondPodInfo, _ := framework.NewPodInfo(secondPod)
	virtual := cloneNodeInfoWithVirtualPod(nodeInfo, secondPodInfo)
	if fitsVirtualNodeAllocatable(virtual) {
		t.Fatal("expected second pod to be rejected once virtual CPU budget is exhausted")
	}
}

func TestVirtualNodeAllocatableReason_ReportsCPU(t *testing.T) {
	nodeInfo := newFrameworkNodeInfo(
		"node-b",
		nil,
		corev1.ResourceList{
			corev1.ResourceCPU:    resource.MustParse("2"),
			corev1.ResourceMemory: resource.MustParse("8Gi"),
			corev1.ResourcePods:   resource.MustParse("4"),
		},
	)
	firstPodInfo, _ := framework.NewPodInfo(newSchedulerTestPod("worker-1"))
	nodeInfo.AddPodInfo(firstPodInfo)
	secondPodInfo, _ := framework.NewPodInfo(newSchedulerTestPod("worker-2"))

	ok, reason := virtualNodeAllocatableReason(cloneNodeInfoWithVirtualPod(nodeInfo, secondPodInfo))

	if ok {
		t.Fatal("expected virtual node to be oversubscribed")
	}
	if !strings.Contains(reason, "cpu") || !strings.Contains(reason, "requested=") || !strings.Contains(reason, "allocatable=") {
		t.Fatalf("reason %q does not explain CPU pressure", reason)
	}
}

func TestDefragPlacementDiagnosticsSummaryIncludesTopRejects(t *testing.T) {
	diag := newDefragPlacementDiagnostics(testDefragNodeSource, "profile-a", []string{"node-a", "node-b"})
	diag.startPod(newDefragWorkerPod("worker-a", testDefragNodeSource, time.Now()))
	diag.setFeasibleNodes([]fwk.NodeInfo{
		newFrameworkNodeInfo("node-a", nil, nil),
		newFrameworkNodeInfo("node-b", nil, nil),
	})
	diag.reject("node-a", "virtual-node-resource", "cpu requested=3000m allocatable=2000m")
	diag.reject("node-b", "allocator-select", "select GPU: insufficient GPUs")

	summary := diag.summary()

	for _, want := range []string{
		"pod=ns1/worker-a",
		"feasible=2",
		"budgetTargets=2",
		"node-a:virtual-node-resource(cpu requested=3000m allocatable=2000m)",
		"node-b:allocator-select(select GPU: insufficient GPUs)",
	} {
		if !strings.Contains(summary, want) {
			t.Fatalf("summary %q missing %q", summary, want)
		}
	}
}

func TestApplyGPUPlacementToBudgetConsumesVirtualGPU(t *testing.T) {
	gpu := gpuWithUsageOnNode("target-gpu-0", "node-target", "100", "10Gi")
	nb := &nodeBudget{
		gpus:      map[string]*tfv1.GPU{gpu.Name: gpu.DeepCopy()},
		totalGPUs: 1,
		usedGPUs:  0,
	}
	req := &tfv1.AllocRequest{
		Count: 1,
		Request: tfv1.Resource{
			Tflops: resource.MustParse("100"),
			Vram:   resource.MustParse("1Gi"),
		},
	}

	applyGPUPlacementToBudget(nb, []*tfv1.GPU{gpu.DeepCopy()}, req)

	if nb.usedGPUs != 1 {
		t.Fatalf("usedGPUs=%d, want 1 after fully-free GPU is consumed", nb.usedGPUs)
	}
	if got := nb.gpus[gpu.Name].Status.Available.Tflops; !got.IsZero() {
		t.Fatalf("available TFLOPs=%s, want exhausted virtual budget", got.String())
	}
}

func TestBuildDefragNodeBudgets_SkipsDeletionMarkedNodes(t *testing.T) {
	budgets, _, _ := buildDefragNodeBudgets(
		"pool-a",
		"",
		map[string]map[string]*tfv1.GPU{
			// Partially-used GPUs so the empty-target gate keeps the node;
			// this test is about node-label filtering, not the empty gate.
			"node-keep": {
				"gpu-1": gpuWithUsage("gpu-1", "pool-a", "60", "6Gi", tfv1.UsedByTensorFusion),
			},
			"node-delete": {
				"gpu-2": gpuWithUsage("gpu-2", "pool-a", "60", "6Gi", tfv1.UsedByTensorFusion),
			},
		},
		map[string]map[types.NamespacedName]struct{}{},
		&fakeNodeInfoLister{
			infos: map[string]fwk.NodeInfo{
				"node-keep": newFrameworkNodeInfo(
					"node-keep",
					nil,
					corev1.ResourceList{
						corev1.ResourceCPU:    resource.MustParse("4"),
						corev1.ResourceMemory: resource.MustParse("16Gi"),
						corev1.ResourcePods:   resource.MustParse("32"),
					},
				),
				"node-delete": newFrameworkNodeInfo(
					"node-delete",
					map[string]string{constants.NodeDeletionMark: constants.TrueStringValue},
					corev1.ResourceList{
						corev1.ResourceCPU:    resource.MustParse("4"),
						corev1.ResourceMemory: resource.MustParse("16Gi"),
						corev1.ResourcePods:   resource.MustParse("32"),
					},
				),
			},
		},
		nil,
	)
	if _, ok := budgets["node-delete"]; ok {
		t.Fatalf("expected deletion-marked node to be excluded, got budgets=%v", budgets)
	}
	if _, ok := budgets["node-keep"]; !ok {
		t.Fatalf("expected healthy node to remain in budget, got budgets=%v", budgets)
	}
}

func TestBuildDefragNodeBudgets_SkipsMissingSchedulerNodeInfo(t *testing.T) {
	budgets, _, _ := buildDefragNodeBudgets(
		"pool-a",
		"source-node",
		map[string]map[string]*tfv1.GPU{
			"source-node": {
				"gpu-source": gpuWithUsage("gpu-source", "pool-a", "50", "5Gi", tfv1.UsedByTensorFusion),
			},
			// Partially-used GPUs so the empty-target gate keeps these
			// nodes; this test is about missing scheduler-cache nodes.
			"node-keep": {
				"gpu-keep": gpuWithUsage("gpu-keep", "pool-a", "70", "7Gi", tfv1.UsedByTensorFusion),
			},
			"node-stale": {
				"gpu-stale": gpuWithUsage("gpu-stale", "pool-a", "70", "7Gi", tfv1.UsedByTensorFusion),
			},
		},
		map[string]map[types.NamespacedName]struct{}{},
		&fakeNodeInfoLister{
			infos: map[string]fwk.NodeInfo{
				"node-keep": newFrameworkNodeInfo(
					"node-keep",
					nil,
					corev1.ResourceList{
						corev1.ResourceCPU:    resource.MustParse("4"),
						corev1.ResourceMemory: resource.MustParse("16Gi"),
						corev1.ResourcePods:   resource.MustParse("32"),
					},
				),
			},
		},
		nil,
	)
	if _, ok := budgets["node-stale"]; ok {
		t.Fatalf("stale node should be excluded, got budgets=%v", budgets)
	}
	if _, ok := budgets["node-keep"]; !ok {
		t.Fatalf("healthy target node should remain, got budgets=%v", budgets)
	}
}

func TestRunDefragStep_NoCandidatesFinishesCampaign(t *testing.T) {
	pool := newDefragTestPool()
	r, _ := newDefragControllerTestReconciler(t, pool)

	result := r.runDefragStep(context.Background(), pool.DeepCopy(), time.Now().Add(-time.Minute))

	if !result.finishCampaign {
		t.Fatalf("expected empty defrag step to finish campaign")
	}
	if result.evictedNode {
		t.Fatalf("empty defrag step should not evict a node")
	}
}

func TestEvaluateDefragGuards_BlockedByActiveEvictedPod(t *testing.T) {
	pool := newDefragTestPool()
	blocker := newPod("evicted-worker")
	blocker.Labels = map[string]string{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}
	blocker.Annotations = map[string]string{
		constants.DefragEvictedPodPoolAnnotation:  pool.Name,
		constants.DefragEvictedPodSinceAnnotation: time.Now().Format(time.RFC3339),
	}
	r, _ := newDefragControllerTestReconciler(t, pool, blocker)

	guard := r.evaluateDefragGuards(context.Background(), pool)
	if guard.err != nil {
		t.Fatalf("guard returned error: %v", guard.err)
	}
	if !guard.blockedByEvictedPod {
		t.Fatalf("expected blockedByEvictedPod=true, got %+v", guard)
	}
	if guard.blockedBySourceNode {
		t.Fatalf("evicted-pod block should be reported on its own, got %+v", guard)
	}
}

func TestHasActiveDefragEvictedPods_ScopedToPool(t *testing.T) {
	pool := newDefragTestPool()
	otherPoolPod := newPod("other-pool-evicted-worker")
	otherPoolPod.Labels = map[string]string{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}
	otherPoolPod.Annotations = map[string]string{
		constants.DefragEvictedPodPoolAnnotation:  "pool-b",
		constants.DefragEvictedPodSinceAnnotation: time.Now().Format(time.RFC3339),
	}
	samePoolPod := newPod("same-pool-evicted-worker")
	samePoolPod.Labels = map[string]string{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}
	samePoolPod.Annotations = map[string]string{
		constants.DefragEvictedPodPoolAnnotation:  pool.Name,
		constants.DefragEvictedPodSinceAnnotation: time.Now().Format(time.RFC3339),
	}

	rOther, _ := newDefragControllerTestReconciler(t, pool, otherPoolPod)
	blocked, err := rOther.hasActiveDefragEvictedPods(context.Background(), pool)
	if err != nil {
		t.Fatalf("check evicted pods for other pool: %v", err)
	}
	if blocked {
		t.Fatalf("evicted pod from another pool must not block pool %s", pool.Name)
	}

	rSame, _ := newDefragControllerTestReconciler(t, pool, samePoolPod)
	blocked, err = rSame.hasActiveDefragEvictedPods(context.Background(), pool)
	if err != nil {
		t.Fatalf("check evicted pods for same pool: %v", err)
	}
	if !blocked {
		t.Fatalf("evicted pod from same pool should block the next defrag step")
	}
}

func TestSweepStaleDefragEvictedPodMarkers_ClearsStaleSamePoolMarker(t *testing.T) {
	pool := newDefragTestPool()
	// Pin TTL to 30m so the test's "older than TTL" intent is independent
	// of the field's CRD default (which is "never").
	pool.Spec.NodeManagerConfig.NodeCompaction.Defrag.EvictedPodMarkerTTL = "30m"
	stalePod := newPod("stale-evicted-worker")
	stalePod.Labels = map[string]string{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}
	stalePod.Annotations = map[string]string{
		constants.DefragEvictedPodPoolAnnotation:  pool.Name,
		constants.DefragEvictedPodSinceAnnotation: time.Now().Add(-2 * time.Hour).Format(time.RFC3339),
	}

	r, kubeClient := newDefragControllerTestReconciler(t, pool, stalePod)
	if err := r.sweepStaleDefragEvictedPodMarkers(context.Background(), pool); err != nil {
		t.Fatalf("sweep stale evicted pod markers: %v", err)
	}

	updated := &corev1.Pod{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Namespace: stalePod.Namespace, Name: stalePod.Name}, updated); err != nil {
		t.Fatalf("get stale pod after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragEvictedPodLabel] == constants.TrueStringValue {
		t.Fatalf("stale defrag-evicted label should be cleared, labels=%v", updated.Labels)
	}

	// Guard now has no reason to block: stale marker was cleaned.
	guard := r.evaluateDefragGuards(context.Background(), pool)
	if guard.err != nil {
		t.Fatalf("guard error after cleanup: %v", guard.err)
	}
	if guard.blockedByEvictedPod || guard.blockedBySourceNode {
		t.Fatalf("guard should be clear after sweeping stale markers, got %+v", guard)
	}
}

func TestSafetySweep_ClearsStaleDefragSourceNodeMarker(t *testing.T) {
	pool := newDefragTestPool()
	staleNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: time.Now().Add(-2 * time.Hour).Format(time.RFC3339),
			},
		},
	}
	r, kubeClient := newDefragControllerTestReconciler(t, pool, staleNode)

	r.runDefragSafetySweep(context.Background(), pool)

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get stale source node after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragSourceNodeLabel] == constants.TrueStringValue {
		t.Fatalf("stale defrag-source label should be cleared, labels=%v", updated.Labels)
	}
	if updated.Annotations[testDefragSourceNodePoolAnnotation] != "" ||
		updated.Annotations[testDefragSourceNodeSinceAnnotation] != "" {
		t.Fatalf("stale defrag-source annotations should be cleared, annotations=%v", updated.Annotations)
	}

	guard := r.evaluateDefragGuards(context.Background(), pool)
	if guard.err != nil {
		t.Fatalf("guard error after cleanup: %v", guard.err)
	}
	if guard.blockedBySourceNode {
		t.Fatalf("guard must not stay blocked once stale source marker is gone: %+v", guard)
	}
}

func TestSafetySweep_ClearsDefragSourceNodeMarkerOnceDrained(t *testing.T) {
	// Happy path: source node still has the since-annotation well within the
	// safety TTL, but the workers are already gone. The marker should clear
	// on the next safety sweep rather than wait out the TTL.
	pool := newDefragTestPool()
	freshSourceNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: time.Now().Add(-5 * time.Minute).Format(time.RFC3339),
			},
		},
	}
	r, kubeClient := newDefragControllerTestReconciler(t, pool, freshSourceNode)

	r.runDefragSafetySweep(context.Background(), pool)

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get source node after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragSourceNodeLabel] == constants.TrueStringValue {
		t.Fatalf("drained defrag-source label should be cleared, labels=%v", updated.Labels)
	}
	if updated.Annotations[testDefragSourceNodePoolAnnotation] != "" ||
		updated.Annotations[testDefragSourceNodeSinceAnnotation] != "" {
		t.Fatalf("drained defrag-source annotations should be cleared, annotations=%v", updated.Annotations)
	}
}

func TestSafetySweepAndGuards_KeepsDefragSourceNodeMarkerWithActiveWorker(t *testing.T) {
	// Workers still on the node -- the safety sweep must keep the marker so
	// we don't release the node back as a target mid-campaign, and the
	// guard must report blockedBySourceNode for the same pool.
	pool := newDefragTestPool()
	freshSourceNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: time.Now().Add(-5 * time.Minute).Format(time.RFC3339),
			},
		},
	}
	activeWorker := newDefragWorkerPod("active-worker", testDefragNodeA, time.Now().Add(-time.Hour))
	r, kubeClient := newDefragControllerTestReconciler(t, pool, freshSourceNode, activeWorker)
	primeAllocatorWorkerStore(t, r)

	r.runDefragSafetySweep(context.Background(), pool)

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get source node after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue {
		t.Fatalf("defrag-source label with active worker should be kept, labels=%v", updated.Labels)
	}

	guard := r.evaluateDefragGuards(context.Background(), pool)
	if guard.err != nil {
		t.Fatalf("guard error: %v", guard.err)
	}
	if !guard.blockedBySourceNode {
		t.Fatalf("expected guard to report blockedBySourceNode=true, got %+v", guard)
	}
	if guard.blockedByEvictedPod {
		t.Fatalf("source-node block should be reported on its own, got %+v", guard)
	}
}

func TestDefragRequeueAfter_ContinuesActiveCampaignQuickly(t *testing.T) {
	result := defragStepResult{evictedNode: true}
	got := defragRequeueAfter(result, 30*time.Minute)
	if got <= 0 || got >= 30*time.Minute {
		t.Fatalf("active defrag campaign should requeue quickly, got %s", got)
	}

	if got := defragRequeueAfter(defragStepResult{finishCampaign: true}, 30*time.Minute); got != 30*time.Minute {
		t.Fatalf("finished campaign should use normal compaction period, got %s", got)
	}

	if got := defragRequeueAfter(defragStepResult{
		finishCampaign: true,
		finishReason:   defragFinishReasonNoCandidates,
		idleStep:       true,
	}, 30*time.Minute); got != defragInWindowIdleRequeue {
		t.Fatalf("idle in-window campaign should requeue at idle cadence, got %s", got)
	}

	if got := defragRequeueAfter(defragStepResult{blockedBySourceNode: true}, 30*time.Minute); got != defragActiveStepRequeue {
		t.Fatalf("source-node block should requeue quickly, got %s", got)
	}
}

func TestSafetySweepAndGuards_BlocksOnLingeringSourceNode(t *testing.T) {
	// Source-node marker on node-A still has an active TF worker, so the
	// safety sweep keeps it. node-B is a perfectly valid low-util candidate
	// in the same pool. The guard must report blockedBySourceNode so the
	// caller never advances to runDefragStep and we don't accumulate
	// multiple source nodes for the same pool.
	const otherNode = "node-b"
	now := time.Now()
	pool := newDefragTestPool()

	sourceNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: now.Add(-5 * time.Minute).Format(time.RFC3339),
			},
		},
	}
	activeWorker := newDefragWorkerPod("worker-source", testDefragNodeA, now.Add(-time.Hour))

	candidateNode := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: otherNode}}
	candidateGPUNode := newDefragGPUNode(otherNode)
	candidateWorker := newDefragWorkerPod("worker-candidate", otherNode, now.Add(-2*time.Hour))

	objects := []ctrlclient.Object{ //nolint:prealloc // verbatim from v1, kept terse for diff parity
		pool, sourceNode, activeWorker, candidateNode, candidateGPUNode, candidateWorker,
	}
	objects = append(objects, newDefragNodeGPUs(otherNode)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	r.runDefragSafetySweep(context.Background(), pool)
	guard := r.evaluateDefragGuards(context.Background(), pool)
	if guard.err != nil {
		t.Fatalf("guard error: %v", guard.err)
	}
	if !guard.blockedBySourceNode {
		t.Fatalf("expected guard to report blockedBySourceNode=true, got %+v", guard)
	}
	if guard.blockedByEvictedPod {
		t.Fatalf("source-node block should be reported on its own, got %+v", guard)
	}
}

func TestHasActiveDefragSourceNodes_ScopedToPool(t *testing.T) {
	pool := newDefragTestPool()

	otherPoolSource := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: "other-pool-source-node",
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  "pool-b",
				testDefragSourceNodeSinceAnnotation: time.Now().Add(-time.Minute).Format(time.RFC3339),
			},
		},
	}
	rOther, _ := newDefragControllerTestReconciler(t, pool, otherPoolSource)
	blocked, err := rOther.hasActiveDefragSourceNodes(context.Background(), pool)
	if err != nil {
		t.Fatalf("check source nodes for other pool: %v", err)
	}
	if blocked {
		t.Fatalf("source node from another pool must not block pool %s", pool.Name)
	}

	samePoolSource := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: time.Now().Add(-time.Minute).Format(time.RFC3339),
			},
		},
	}
	rSame, _ := newDefragControllerTestReconciler(t, pool, samePoolSource)
	blocked, err = rSame.hasActiveDefragSourceNodes(context.Background(), pool)
	if err != nil {
		t.Fatalf("check source nodes for same pool: %v", err)
	}
	if !blocked {
		t.Fatalf("source node from same pool should block the next defrag step")
	}
}

func TestEvictedPodMarkerTTL_IndependentFromMaxDuration(t *testing.T) {
	// MaxDuration is generous (2h) but EvictedPodMarkerTTL is short (10m).
	// A pod marked 30m ago must therefore be treated as stale and cleaned,
	// proving the TTL is read from its own field rather than reusing
	// MaxDuration.
	pool := newDefragTestPool()
	pool.Spec.NodeManagerConfig.NodeCompaction.Defrag.MaxDuration = "2h"
	pool.Spec.NodeManagerConfig.NodeCompaction.Defrag.EvictedPodMarkerTTL = "10m"

	stalePod := newPod("stale-evicted-worker")
	stalePod.Labels = map[string]string{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}
	stalePod.Annotations = map[string]string{
		constants.DefragEvictedPodPoolAnnotation:  pool.Name,
		constants.DefragEvictedPodSinceAnnotation: time.Now().Add(-30 * time.Minute).Format(time.RFC3339),
	}

	r, kubeClient := newDefragControllerTestReconciler(t, pool, stalePod)
	if err := r.sweepStaleDefragEvictedPodMarkers(context.Background(), pool); err != nil {
		t.Fatalf("sweep evicted pod markers: %v", err)
	}
	blocked, err := r.hasActiveDefragEvictedPods(context.Background(), pool)
	if err != nil {
		t.Fatalf("check evicted pod marker TTL: %v", err)
	}
	if blocked {
		t.Fatalf("pod older than EvictedPodMarkerTTL should not block; MaxDuration must not leak in")
	}

	updated := &corev1.Pod{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Namespace: stalePod.Namespace, Name: stalePod.Name}, updated); err != nil {
		t.Fatalf("get stale pod after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragEvictedPodLabel] == constants.TrueStringValue {
		t.Fatalf("stale defrag-evicted label should be cleared, labels=%v", updated.Labels)
	}
}

func TestEvictedPodMarkerTTL_NeverKeepsMarkerActiveIndefinitely(t *testing.T) {
	// "never" disables expiry, which is the new default for this field.
	// A pod marked 24h ago must still be honored: sweep does not clean it
	// and hasActiveDefragEvictedPods keeps the next defrag step blocked
	// until external lifecycle removes the pod.
	pool := newDefragTestPool()
	pool.Spec.NodeManagerConfig.NodeCompaction.Defrag.EvictedPodMarkerTTL = "never"

	oldPod := newPod("very-old-evicted-worker")
	oldPod.Labels = map[string]string{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}
	oldPod.Annotations = map[string]string{
		constants.DefragEvictedPodPoolAnnotation:  pool.Name,
		constants.DefragEvictedPodSinceAnnotation: time.Now().Add(-24 * time.Hour).Format(time.RFC3339),
	}

	r, kubeClient := newDefragControllerTestReconciler(t, pool, oldPod)
	if err := r.sweepStaleDefragEvictedPodMarkers(context.Background(), pool); err != nil {
		t.Fatalf("sweep evicted pod markers: %v", err)
	}

	updated := &corev1.Pod{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Namespace: oldPod.Namespace, Name: oldPod.Name}, updated); err != nil {
		t.Fatalf("get pod after sweep: %v", err)
	}
	if updated.Labels[constants.DefragEvictedPodLabel] != constants.TrueStringValue {
		t.Fatalf("evicted-pod marker must NOT be cleared when TTL=never, labels=%v", updated.Labels)
	}

	blocked, err := r.hasActiveDefragEvictedPods(context.Background(), pool)
	if err != nil {
		t.Fatalf("hasActiveDefragEvictedPods: %v", err)
	}
	if !blocked {
		t.Fatalf("hasActiveDefragEvictedPods must keep blocking when TTL=never")
	}
}

func TestEvictWorkerPods_RealFailurePlacesNodeOnEvictSkipList(t *testing.T) {
	// EvictV1 returns a real (non-NotFound) error on the first pod. The
	// node must end up on the same-pool evict-skip list and the source-node
	// marker must be cleared so this pool's other defrag candidates are not
	// blocked by hasActiveDefragSourceNodes.
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}}

	fakeClient := clientgofake.NewClientset(newPod("p1"))
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		return true, nil, errors.New("simulated webhook reject")
	})
	r, kubeClient := newDefragControllerTestReconciler(t, pool, node)
	r.KubeClient = fakeClient

	cand := &defragCandidate{
		nodeName:   testDefragNodeA,
		workerPods: []*corev1.Pod{newPod("p1")},
	}
	stats := &defragRunStats{}
	if r.evictWorkerPods(context.Background(), pool, cand, stats, &errLogger{}) {
		t.Fatalf("expected abort=false")
	}
	if stats.EvictionFailures != 1 {
		t.Fatalf("evictionFailures=%d want 1", stats.EvictionFailures)
	}

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get node after evict-skip mark: %v", err)
	}
	if updated.Labels[constants.DefragEvictSkipNodeLabel] != constants.TrueStringValue {
		t.Fatalf("expected evict-skip label on node, labels=%v", updated.Labels)
	}
	if owner := updated.Annotations[constants.DefragEvictSkipNodePoolAnnotation]; owner != pool.Name {
		t.Fatalf("expected evict-skip pool annotation %q, got %q (annotations=%v)", pool.Name, owner, updated.Annotations)
	}
	if updated.Annotations[constants.DefragEvictSkipNodeReasonAnnotation] == "" {
		t.Fatalf("expected evict-skip reason annotation, annotations=%v", updated.Annotations)
	}
	if rawSince := updated.Annotations[constants.DefragEvictSkipNodeSinceAnnotation]; rawSince == "" {
		t.Fatalf("expected evict-skip since annotation, annotations=%v", updated.Annotations)
	} else if _, err := time.Parse(time.RFC3339, rawSince); err != nil {
		t.Fatalf("evict-skip since annotation should be RFC3339, got %q: %v", rawSince, err)
	}
	if updated.Labels[constants.DefragSourceNodeLabel] == constants.TrueStringValue {
		t.Fatalf("source-node marker should be cleared after evict-skip mark, labels=%v", updated.Labels)
	}
}

func TestCollectDefragCandidates_SkipsEvictSkipNode(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragEvictSkipNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				constants.DefragEvictSkipNodePoolAnnotation:  pool.Name,
				constants.DefragEvictSkipNodeSinceAnnotation: now.Format(time.RFC3339),
			},
		},
	}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	worker := newDefragWorkerPod("worker-old", testDefragNodeA, now.Add(-2*time.Hour))
	objects := []ctrlclient.Object{pool, node, gpuNode, worker} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	objects = append(objects, newDefragNodeGPUs(testDefragNodeA)...)

	r, _ := newDefragControllerTestReconciler(t, objects...)
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()

	candidates, err := r.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates: %v", err)
	}
	if len(candidates) != 0 {
		t.Fatalf("evict-skip node must not appear as candidate, got %d", len(candidates))
	}

	// Cross-pool evict-skip must NOT block this pool: another node carrying
	// the marker for a different pool should still be selectable here.
	otherEvictSkipNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: "node-b",
			Labels: map[string]string{
				constants.DefragEvictSkipNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				constants.DefragEvictSkipNodePoolAnnotation:  "pool-b",
				constants.DefragEvictSkipNodeSinceAnnotation: now.Format(time.RFC3339),
			},
		},
	}
	otherGPUNode := newDefragGPUNode("node-b")
	otherWorker := newDefragWorkerPod("worker-old-b", "node-b", now.Add(-2*time.Hour))
	moreObjects := []ctrlclient.Object{otherEvictSkipNode, otherGPUNode, otherWorker} //nolint:prealloc // verbatim from v1, kept terse for diff parity
	moreObjects = append(moreObjects, newDefragNodeGPUs("node-b")...)
	moreObjects = append(moreObjects, objects...)

	r2, _ := newDefragControllerTestReconciler(t, moreObjects...)
	r2.KubeClient = clientgofake.NewClientset(newDefragWorkerPDB())
	if err := r2.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r2.Allocator.ReconcileAllocationStateForTesting()
	candidates, err = r2.collectDefragCandidates(context.Background(), pool, &defragRunStats{})
	if err != nil {
		t.Fatalf("collect defrag candidates (cross-pool): %v", err)
	}
	if len(candidates) != 1 || candidates[0].nodeName != "node-b" {
		t.Fatalf("expected node-b to be the only candidate, got %+v", candidates)
	}
}

func TestCleanupStaleDefragEvictSkipMarkers_ReleasesEmptyNode(t *testing.T) {
	// Node has the evict-skip marker but no active TF worker -- the marker
	// has done its job and must be released so the next campaign can
	// re-evaluate the node.
	pool := newDefragTestPool()
	skippedNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragEvictSkipNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				constants.DefragEvictSkipNodePoolAnnotation:   pool.Name,
				constants.DefragEvictSkipNodeSinceAnnotation:  time.Now().Add(-time.Hour).Format(time.RFC3339),
				constants.DefragEvictSkipNodeReasonAnnotation: "evict failed: timeout",
			},
		},
	}

	r, kubeClient := newDefragControllerTestReconciler(t, pool, skippedNode)
	if err := r.cleanupStaleDefragEvictSkipMarkers(context.Background(), pool); err != nil {
		t.Fatalf("cleanup evict-skip markers: %v", err)
	}

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get node after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragEvictSkipNodeLabel] == constants.TrueStringValue {
		t.Fatalf("evict-skip label should be cleared on empty node, labels=%v", updated.Labels)
	}
	if updated.Annotations[constants.DefragEvictSkipNodePoolAnnotation] != "" ||
		updated.Annotations[constants.DefragEvictSkipNodeSinceAnnotation] != "" ||
		updated.Annotations[constants.DefragEvictSkipNodeReasonAnnotation] != "" {
		t.Fatalf("evict-skip annotations should be cleared, annotations=%v", updated.Annotations)
	}
}

func TestClearAllDefragEvictSkipMarkersForPool_ScopedToPool(t *testing.T) {
	// Campaign-scoped release: every evict-skip marker owned by THIS pool
	// must drop, even if its node still has a stuck TF worker. Markers
	// owned by another pool must remain untouched.
	pool := newDefragTestPool()

	stuckWorker := newDefragWorkerPod("stuck", testDefragNodeA, time.Now().Add(-time.Hour))
	samePoolNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragEvictSkipNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				constants.DefragEvictSkipNodePoolAnnotation:  pool.Name,
				constants.DefragEvictSkipNodeSinceAnnotation: time.Now().Format(time.RFC3339),
			},
		},
	}
	otherPoolNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: "node-b",
			Labels: map[string]string{
				constants.DefragEvictSkipNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				constants.DefragEvictSkipNodePoolAnnotation:  "pool-b",
				constants.DefragEvictSkipNodeSinceAnnotation: time.Now().Format(time.RFC3339),
			},
		},
	}

	r, kubeClient := newDefragControllerTestReconciler(t, pool, samePoolNode, otherPoolNode, stuckWorker)
	if err := r.clearAllDefragEvictSkipMarkersForPool(context.Background(), pool); err != nil {
		t.Fatalf("clear evict-skip markers: %v", err)
	}

	updatedSame := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updatedSame); err != nil {
		t.Fatalf("get same-pool node after clear: %v", err)
	}
	if updatedSame.Labels[constants.DefragEvictSkipNodeLabel] == constants.TrueStringValue {
		t.Fatalf("same-pool evict-skip label must be cleared even with active worker, labels=%v", updatedSame.Labels)
	}
	if updatedSame.Annotations[constants.DefragEvictSkipNodePoolAnnotation] != "" ||
		updatedSame.Annotations[constants.DefragEvictSkipNodeSinceAnnotation] != "" {
		t.Fatalf("same-pool evict-skip annotations must be cleared, annotations=%v", updatedSame.Annotations)
	}

	updatedOther := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: "node-b"}, updatedOther); err != nil {
		t.Fatalf("get other-pool node after clear: %v", err)
	}
	if updatedOther.Labels[constants.DefragEvictSkipNodeLabel] != constants.TrueStringValue {
		t.Fatalf("cross-pool evict-skip label must be preserved, labels=%v", updatedOther.Labels)
	}
	if updatedOther.Annotations[constants.DefragEvictSkipNodePoolAnnotation] != "pool-b" {
		t.Fatalf("cross-pool evict-skip pool annotation must be preserved, annotations=%v", updatedOther.Annotations)
	}
}

func TestCleanupStaleDefragEvictSkipMarkers_KeepsNodeWithActiveWorker(t *testing.T) {
	// Node still has an active TF worker (the eviction failure left a
	// stuck pod behind). The evict-skip marker must stick around so this
	// pool's defrag keeps skipping the node.
	pool := newDefragTestPool()
	skippedNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragEvictSkipNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				constants.DefragEvictSkipNodePoolAnnotation:  pool.Name,
				constants.DefragEvictSkipNodeSinceAnnotation: time.Now().Add(-time.Hour).Format(time.RFC3339),
			},
		},
	}
	stuckWorker := newDefragWorkerPod("stuck-worker", testDefragNodeA, time.Now().Add(-time.Hour))

	r, kubeClient := newDefragControllerTestReconciler(t, pool, skippedNode, stuckWorker)
	primeAllocatorWorkerStore(t, r)
	if err := r.cleanupStaleDefragEvictSkipMarkers(context.Background(), pool); err != nil {
		t.Fatalf("cleanup evict-skip markers: %v", err)
	}

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get node after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragEvictSkipNodeLabel] != constants.TrueStringValue {
		t.Fatalf("evict-skip label must be kept while worker is still on node, labels=%v", updated.Labels)
	}
}

func TestSourceNodeMarkerTTL_IndependentFromMaxDuration(t *testing.T) {
	// Symmetric to the evicted-pod case: SourceNodeMarkerTTL must drive
	// stale source-node cleanup independently of MaxDuration.
	pool := newDefragTestPool()
	pool.Spec.NodeManagerConfig.NodeCompaction.Defrag.MaxDuration = "2h"
	pool.Spec.NodeManagerConfig.NodeCompaction.Defrag.SourceNodeMarkerTTL = "10m"

	staleNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: time.Now().Add(-30 * time.Minute).Format(time.RFC3339),
			},
		},
	}
	// Active worker forces hasActiveTensorFusionWorkerOnNode==true so that
	// stale cleanup must rely solely on the TTL (not the no-workers shortcut).
	activeWorker := newDefragWorkerPod("worker-active", testDefragNodeA, time.Now().Add(-time.Hour))

	r, kubeClient := newDefragControllerTestReconciler(t, pool, staleNode, activeWorker)
	primeAllocatorWorkerStore(t, r)
	if err := r.cleanupStaleDefragSourceMarkers(context.Background(), pool); err != nil {
		t.Fatalf("cleanup stale source markers: %v", err)
	}

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get stale source node after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragSourceNodeLabel] == constants.TrueStringValue {
		t.Fatalf("stale defrag-source label should be cleared by SourceNodeMarkerTTL, labels=%v", updated.Labels)
	}
}

func TestSourceNodeMarkerTTL_NeverKeepsMarkerWithStuckWorker(t *testing.T) {
	// SourceNodeMarkerTTL=never disables the safety net: as long as the
	// node still has an active TF worker, the marker must persist
	// regardless of how old the since-annotation is. The hasActiveWorkers
	// shortcut still wins when workers drain (covered separately by
	// TestSafetySweep_ClearsDefragSourceNodeMarkerOnceDrained).
	pool := newDefragTestPool()
	pool.Spec.NodeManagerConfig.NodeCompaction.Defrag.SourceNodeMarkerTTL = "never"

	veryOldNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: time.Now().Add(-24 * time.Hour).Format(time.RFC3339),
			},
		},
	}
	stuckWorker := newDefragWorkerPod("worker-stuck", testDefragNodeA, time.Now().Add(-time.Hour))

	r, kubeClient := newDefragControllerTestReconciler(t, pool, veryOldNode, stuckWorker)
	primeAllocatorWorkerStore(t, r)
	if err := r.cleanupStaleDefragSourceMarkers(context.Background(), pool); err != nil {
		t.Fatalf("cleanup stale source markers: %v", err)
	}

	updated := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updated); err != nil {
		t.Fatalf("get source node after cleanup: %v", err)
	}
	if updated.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue {
		t.Fatalf("source-node marker must NOT be cleared when TTL=never and workers are stuck, labels=%v", updated.Labels)
	}
}

func TestRunDefragCandidateLoop_StopsAfterFirstEvictedNode(t *testing.T) {
	candidates := []*defragCandidate{
		{nodeName: testDefragNodeA},
		{nodeName: "node-b"},
	}
	stats := &defragRunStats{}
	visited := []string{}

	result := runDefragCandidateLoop(context.Background(), candidates, stats, func(cand *defragCandidate) defragCandidateOutcome {
		visited = append(visited, cand.nodeName)
		return defragCandidateEvicted
	})

	if !result.evictedNode {
		t.Fatalf("expected one node to be evicted")
	}
	if result.finishCampaign {
		t.Fatalf("evicting one node should not finish the campaign")
	}
	if result.finishReason != defragFinishReasonNone {
		t.Fatalf("eviction outcome should carry no finishReason, got %v", result.finishReason)
	}
	if result.idleStep {
		t.Fatalf("eviction outcome must not be idle")
	}
	if stats.ProcessedNodes != 1 {
		t.Fatalf("processedNodes=%d want 1", stats.ProcessedNodes)
	}
	if len(visited) != 1 || visited[0] != testDefragNodeA {
		t.Fatalf("visited=%v want only node-a", visited)
	}
}

func TestRunDefragCandidateLoop_SkipsAndContinuesToNextCandidate(t *testing.T) {
	candidates := []*defragCandidate{
		{nodeName: testDefragNodeA},
		{nodeName: "node-b"},
	}
	stats := &defragRunStats{}
	visited := []string{}

	result := runDefragCandidateLoop(context.Background(), candidates, stats, func(cand *defragCandidate) defragCandidateOutcome {
		visited = append(visited, cand.nodeName)
		if cand.nodeName == testDefragNodeA {
			return defragCandidateSkipped
		}
		return defragCandidateEvicted
	})

	if !result.evictedNode {
		t.Fatalf("expected second candidate to be evicted")
	}
	if stats.ProcessedNodes != 2 {
		t.Fatalf("processedNodes=%d want 2", stats.ProcessedNodes)
	}
	if fmt.Sprint(visited) != "[node-a node-b]" {
		t.Fatalf("visited=%v", visited)
	}
}

func TestRunDefragCandidateLoop_AllSkippedReportsAllSkippedReason(t *testing.T) {
	candidates := []*defragCandidate{
		{nodeName: testDefragNodeA},
		{nodeName: "node-b"},
	}
	stats := &defragRunStats{}
	result := runDefragCandidateLoop(context.Background(), candidates, stats, func(_ *defragCandidate) defragCandidateOutcome {
		return defragCandidateSkipped
	})
	if !result.finishCampaign {
		t.Fatalf("all-skipped should finish the campaign loop")
	}
	if result.finishReason != defragFinishReasonAllSkipped {
		t.Fatalf("finishReason=%v want allSkipped", result.finishReason)
	}
	if !result.idleStep {
		t.Fatalf("all-skipped must be marked idle")
	}
	if stats.ProcessedNodes != len(candidates) {
		t.Fatalf("processedNodes=%d want %d", stats.ProcessedNodes, len(candidates))
	}
}

func TestRunDefragCandidateLoop_CtxDoneReportsDeadlineReason(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	stats := &defragRunStats{}
	result := runDefragCandidateLoop(ctx, []*defragCandidate{
		{nodeName: testDefragNodeA},
		{nodeName: "node-b"},
	}, stats, func(_ *defragCandidate) defragCandidateOutcome {
		t.Fatalf("process should not be invoked when ctx is already done")
		return defragCandidateSkipped
	})
	if !result.finishCampaign {
		t.Fatalf("ctx-done should finish the campaign loop")
	}
	if result.finishReason != defragFinishReasonDeadline {
		t.Fatalf("finishReason=%v want deadline", result.finishReason)
	}
	if !stats.DeadlineExceeded {
		t.Fatalf("stats.DeadlineExceeded must be set on ctx-done")
	}
	if result.idleStep {
		t.Fatalf("deadline outcome is not idle")
	}
}

func TestRunDefragCandidateLoop_DeadlineOutcomeClosesCampaign(t *testing.T) {
	candidates := []*defragCandidate{
		{nodeName: testDefragNodeA},
		{nodeName: "node-b"},
	}
	stats := &defragRunStats{}
	calls := 0
	result := runDefragCandidateLoop(context.Background(), candidates, stats, func(_ *defragCandidate) defragCandidateOutcome {
		calls++
		stats.DeadlineExceeded = true
		return defragCandidateDeadline
	})
	if calls != 1 {
		t.Fatalf("deadline outcome must short-circuit after the first candidate, got calls=%d", calls)
	}
	if !result.finishCampaign || result.finishReason != defragFinishReasonDeadline {
		t.Fatalf("deadline outcome must close campaign with reason=deadline, got %+v", result)
	}
	if result.idleStep {
		t.Fatalf("deadline outcome is not idle")
	}
	if !stats.DeadlineExceeded {
		t.Fatalf("stats.DeadlineExceeded must propagate")
	}
}

func TestDecideDefragCampaignProgress_WindowKeepsRetryingUntilDeadline(t *testing.T) {
	campaignStart := time.Date(2026, 5, 25, 1, 0, 0, 0, time.UTC)
	deadline := campaignStart.Add(60 * time.Minute)

	cases := []struct {
		name        string
		result      defragStepResult
		now         time.Time
		wantAdvance bool
		wantReason  defragFinishReason
	}{
		{
			name:        "noCandidates inside window keeps anchor",
			result:      defragStepResult{finishCampaign: true, finishReason: defragFinishReasonNoCandidates, idleStep: true},
			now:         campaignStart.Add(5 * time.Minute),
			wantAdvance: false,
			wantReason:  defragFinishReasonNone,
		},
		{
			name:        "allSkipped inside window keeps anchor",
			result:      defragStepResult{finishCampaign: true, finishReason: defragFinishReasonAllSkipped, idleStep: true},
			now:         campaignStart.Add(30 * time.Minute),
			wantAdvance: false,
			wantReason:  defragFinishReasonNone,
		},
		{
			name:        "evictedNode never advances anchor",
			result:      defragStepResult{evictedNode: true},
			now:         campaignStart.Add(15 * time.Minute),
			wantAdvance: false,
			wantReason:  defragFinishReasonNone,
		},
		{
			name:        "abortedNode never advances anchor",
			result:      defragStepResult{abortedNode: true},
			now:         campaignStart.Add(15 * time.Minute),
			wantAdvance: false,
			wantReason:  defragFinishReasonNone,
		},
		{
			name:        "deadline outcome advances anchor",
			result:      defragStepResult{finishCampaign: true, finishReason: defragFinishReasonDeadline},
			now:         deadline,
			wantAdvance: true,
			wantReason:  defragFinishReasonDeadline,
		},
		{
			name:        "wall-clock past deadline advances anchor even on idle outcome",
			result:      defragStepResult{finishCampaign: true, finishReason: defragFinishReasonAllSkipped, idleStep: true},
			now:         deadline.Add(time.Second),
			wantAdvance: true,
			wantReason:  defragFinishReasonWindowClosed,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotReason, gotAdvance := decideDefragCampaignProgress(tc.result, tc.now, deadline)
			if gotAdvance != tc.wantAdvance {
				t.Fatalf("advance=%v want %v (reason=%s)", gotAdvance, tc.wantAdvance, gotReason)
			}
			if gotReason != tc.wantReason {
				t.Fatalf("reason=%s want %s", gotReason, tc.wantReason)
			}
		})
	}
}

func TestAdvanceCampaignAnchor_PersistsLastDefragTime(t *testing.T) {
	pool := newDefragTestPool()
	r, kubeClient := newDefragControllerTestReconciler(t, pool)

	campaignStart := time.Now().Add(-15 * time.Minute).Truncate(time.Second)
	r.advanceCampaignAnchor(context.Background(), pool, campaignStart, defragFinishReasonDeadline)

	updated := &tfv1.GPUPool{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: pool.Name}, updated); err != nil {
		t.Fatalf("get pool after advanceCampaignAnchor: %v", err)
	}
	if updated.Status.LastDefragTime == nil {
		t.Fatalf("advanceCampaignAnchor should have persisted LastDefragTime")
	}
	if !updated.Status.LastDefragTime.Time.Equal(campaignStart) {
		t.Fatalf("LastDefragTime=%v want %v", updated.Status.LastDefragTime.Time, campaignStart)
	}
}

func TestFindFreshDefragWorker(t *testing.T) {
	now := time.Now()
	fresh := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{
		Namespace:         "ns",
		Name:              "worker-fresh",
		CreationTimestamp: metav1.NewTime(now.Add(-time.Minute)),
	}}
	old := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{
		Namespace:         "ns",
		Name:              "worker-old",
		CreationTimestamp: metav1.NewTime(now.Add(-time.Hour)),
	}}

	got, ok := findFreshDefragWorker(now, 30*time.Minute, []*corev1.Pod{old, fresh})
	if !ok {
		t.Fatal("expected fresh worker to be detected")
	}
	if got.Name != fresh.Name {
		t.Fatalf("got %s want %s", got.Name, fresh.Name)
	}

	if pod, ok := findFreshDefragWorker(now, 30*time.Minute, []*corev1.Pod{old}); ok {
		t.Fatalf("old worker should not be fresh, got %s/%s", pod.Namespace, pod.Name)
	}
}

func newDefragControllerTestReconciler(
	t *testing.T,
	objects ...ctrlclient.Object,
) (*GPUPoolCompactionReconciler, ctrlclient.Client) {
	t.Helper()

	scheme := runtime.NewScheme()
	if err := tfv1.AddToScheme(scheme); err != nil {
		t.Fatalf("add TensorFusion scheme: %v", err)
	}
	if err := corev1.AddToScheme(scheme); err != nil {
		t.Fatalf("add core/v1 scheme: %v", err)
	}

	kubeClient := fake.NewClientBuilder().
		WithScheme(scheme).
		WithStatusSubresource(&tfv1.GPUPool{}).
		WithIndex(&corev1.Pod{}, constants.NodeNameFieldRef, func(obj ctrlclient.Object) []string {
			pod := obj.(*corev1.Pod)
			return []string{pod.Spec.NodeName}
		}).
		WithObjects(objects...).
		Build()

	allocator := gpuallocator.NewGpuAllocator(context.Background(), nil, kubeClient, time.Minute)
	allocator.SetAllocatorReady()

	return &GPUPoolCompactionReconciler{
		Client:    kubeClient,
		Scheme:    scheme,
		Recorder:  events.NewFakeRecorder(16),
		Allocator: allocator,
		// Empty clientset so PDB-required filter has something to query.
		// Tests that need real PDBs override r.KubeClient explicitly.
		KubeClient: clientgofake.NewClientset(),
	}, kubeClient
}

// primeAllocatorWorkerStore initializes the allocator's GPU + worker stores
// from the fake client so tests that exercise hasActiveTensorFusionWorkerOnNode
// (which now reads from nodeWorkerStore) see the seeded worker pods.
func primeAllocatorWorkerStore(t *testing.T, r *GPUPoolCompactionReconciler) {
	t.Helper()
	if err := r.Allocator.InitGPUAndQuotaStore(); err != nil {
		t.Fatalf("init GPU store: %v", err)
	}
	r.Allocator.ReconcileAllocationStateForTesting()
}

func newDefragTestPool() *tfv1.GPUPool {
	return &tfv1.GPUPool{
		ObjectMeta: metav1.ObjectMeta{Name: "pool-a"},
		Spec: tfv1.GPUPoolSpec{
			NodeManagerConfig: &tfv1.NodeManagerConfig{
				NodeCompaction: &tfv1.NodeCompaction{
					Defrag: &tfv1.NodeDefragConfig{
						Enabled:                     true,
						Schedule:                    "0 3 * * *",
						Timezone:                    "UTC",
						MaxDuration:                 "30m",
						UtilizationThresholdPercent: 40,
					},
				},
			},
		},
	}
}

func newDefragWorkerPod(name, nodeName string, createdAt time.Time) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace:         "ns1",
			Name:              name,
			UID:               types.UID(name + "-uid"),
			CreationTimestamp: metav1.NewTime(createdAt),
			Labels: map[string]string{
				constants.LabelComponent: constants.ComponentWorker,
				constants.WorkloadKey:    "workload-a",
			},
			Annotations: map[string]string{
				constants.GpuPoolKey:              "pool-a",
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "10",
				constants.VRAMRequestAnnotation:   "1Gi",
				constants.TFLOPSLimitAnnotation:   "10",
				constants.VRAMLimitAnnotation:     "1Gi",
				constants.GPUDeviceIDsAnnotation:  fmt.Sprintf("%s-gpu-0", nodeName),
			},
		},
		Spec: corev1.PodSpec{
			NodeName: nodeName,
			Containers: []corev1.Container{{
				Name:  "main",
				Image: "worker:test",
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}
}

// newNativeGPUPod fabricates a non-TF pod that holds the given native GPU
// resource. The request is always set (matching real cluster admission
// behaviour where limits propagate to requests); alsoLimits=true mirrors
// the typical pod that pins both sides.
func newNativeGPUPod(name, nodeName string, resourceName corev1.ResourceName, alsoLimits bool) *corev1.Pod {
	resources := corev1.ResourceRequirements{
		Requests: corev1.ResourceList{resourceName: resource.MustParse("1")},
	}
	if alsoLimits {
		resources.Limits = corev1.ResourceList{resourceName: resource.MustParse("1")}
	}
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      name,
			UID:       types.UID(name + "-uid"),
		},
		Spec: corev1.PodSpec{
			NodeName: nodeName,
			Containers: []corev1.Container{{
				Name:      "main",
				Image:     "native-gpu:test",
				Resources: resources,
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}
}

// newDefragNodeGPUs builds a fixed 4-GPU layout for the defrag test pool.
// All defrag tests share the same "pool-a" defined by newDefragTestPool,
// so the pool name is hardcoded rather than parameterized.
func newDefragNodeGPUs(nodeName string) []ctrlclient.Object {
	out := make([]ctrlclient.Object, 0, 4)
	for i := 0; i < 4; i++ {
		availableTflops := "100"
		if i == 0 {
			availableTflops = "50"
		}
		out = append(out, gpuWithUsageOnNode(
			fmt.Sprintf("%s-gpu-%d", nodeName, i),
			nodeName,
			availableTflops,
			"10Gi",
		))
	}
	return out
}

func gpuWithUsageOnNode(name, nodeName, avTflops, avVram string) *tfv1.GPU {
	g := gpuWithUsage(name, "pool-a", avTflops, avVram, tfv1.UsedByTensorFusion)
	g.Status.NodeSelector = map[string]string{
		constants.KubernetesHostNameLabel: nodeName,
	}
	return g
}

// newDefragGPUNode is hardcoded to "pool-a" because every defrag test
// uses the same pool defined by newDefragTestPool.
func newDefragGPUNode(name string) *tfv1.GPUNode {
	return &tfv1.GPUNode{
		ObjectMeta: metav1.ObjectMeta{
			Name: name,
			Labels: map[string]string{
				fmt.Sprintf(constants.GPUNodePoolIdentifierLabelFormat, "pool-a"): constants.TrueStringValue,
			},
		},
		Status: tfv1.GPUNodeStatus{
			Phase: tfv1.TensorFusionGPUNodePhaseRunning,
		},
	}
}

// newDefragWorkerPDB returns a PDB whose selector matches the labels set
// by newDefragWorkerPod, so candidate filtering treats the worker as
// PDB-covered.
func newDefragWorkerPDB() *policyv1.PodDisruptionBudget {
	return &policyv1.PodDisruptionBudget{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      "pdb-worker",
		},
		Spec: policyv1.PodDisruptionBudgetSpec{
			Selector: &metav1.LabelSelector{
				MatchLabels: map[string]string{
					constants.LabelComponent: constants.ComponentWorker,
					constants.WorkloadKey:    "workload-a",
				},
			},
		},
		Status: policyv1.PodDisruptionBudgetStatus{
			DisruptionsAllowed: 1,
		},
	}
}

// assertWarningEvent drains the FakeRecorder and fails the test unless one
// of the events is a Warning matching `reason` and contains `substr`.
func assertWarningEvent(t *testing.T, recorder events.EventRecorder, reason, substr string) {
	t.Helper()
	fr, ok := recorder.(*events.FakeRecorder)
	if !ok {
		t.Fatalf("recorder is %T, want *events.FakeRecorder", recorder)
	}
	for {
		select {
		case ev := <-fr.Events:
			if strings.Contains(ev, "Warning "+reason) && strings.Contains(ev, substr) {
				return
			}
		default:
			t.Fatalf("no Warning %q event matched substr %q", reason, substr)
		}
	}
}

// assertNoEvent drains the FakeRecorder and fails the test if any event
// carries the given reason.
func assertNoEvent(t *testing.T, recorder events.EventRecorder, reason string) {
	t.Helper()
	fr, ok := recorder.(*events.FakeRecorder)
	if !ok {
		t.Fatalf("recorder is %T, want *events.FakeRecorder", recorder)
	}
	for {
		select {
		case ev := <-fr.Events:
			if strings.Contains(ev, reason) {
				t.Fatalf("unexpected event %q", ev)
			}
		default:
			return
		}
	}
}

type fakeNodeInfoLister struct {
	infos map[string]fwk.NodeInfo
}

func (l *fakeNodeInfoLister) List() ([]fwk.NodeInfo, error) {
	out := make([]fwk.NodeInfo, 0, len(l.infos))
	for _, info := range l.infos {
		out = append(out, info)
	}
	return out, nil
}

func (l *fakeNodeInfoLister) HavePodsWithAffinityList() ([]fwk.NodeInfo, error) {
	return l.List()
}

func (l *fakeNodeInfoLister) HavePodsWithRequiredAntiAffinityList() ([]fwk.NodeInfo, error) {
	return l.List()
}

func (l *fakeNodeInfoLister) Get(nodeName string) (fwk.NodeInfo, error) {
	info, ok := l.infos[nodeName]
	if !ok {
		return nil, fmt.Errorf("node %s not found", nodeName)
	}
	return info, nil
}

func newFrameworkNodeInfo(name string, labels map[string]string, allocatable corev1.ResourceList) fwk.NodeInfo {
	info := framework.NewNodeInfo()
	info.SetNode(&corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name:   name,
			Labels: labels,
		},
		Status: corev1.NodeStatus{
			Allocatable: allocatable,
		},
	})
	return info
}

func newSchedulerTestPod(name string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "ns1",
			Name:      name,
		},
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{{
				Name: "main",
				Resources: corev1.ResourceRequirements{
					Requests: corev1.ResourceList{
						corev1.ResourceCPU:    resource.MustParse("1500m"),
						corev1.ResourceMemory: resource.MustParse("1Gi"),
					},
				},
			}},
		},
	}
}

func TestRunDefragSafetySweep_RunsAllThreeEvenWhenEvictedPodActive(t *testing.T) {
	// Core fix this refactor delivers: an active (non-stale) defrag-evicted
	// pod must NOT short-circuit the safety sweep. Stale source-node /
	// evict-skip markers belonging to the same pool must still be cleaned
	// in this reconcile, so the next campaign has a clean slate.
	now := time.Now()
	pool := newDefragTestPool()

	activeEvictedPod := newPod("active-evicted")
	activeEvictedPod.Labels = map[string]string{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}
	activeEvictedPod.Annotations = map[string]string{
		constants.DefragEvictedPodPoolAnnotation:  pool.Name,
		constants.DefragEvictedPodSinceAnnotation: now.Format(time.RFC3339),
	}

	staleSourceNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: now.Add(-2 * time.Hour).Format(time.RFC3339),
			},
		},
	}

	staleEvictSkipNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: "node-evict-skip",
			Labels: map[string]string{
				constants.DefragEvictSkipNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				constants.DefragEvictSkipNodePoolAnnotation: pool.Name,
				constants.DefragEvictSkipNodeSinceAnnotation: now.Add(-time.Minute).
					Format(time.RFC3339),
				constants.DefragEvictSkipNodeReasonAnnotation: "simulated-eviction-failure",
			},
		},
	}

	r, kubeClient := newDefragControllerTestReconciler(t,
		pool, activeEvictedPod, staleSourceNode, staleEvictSkipNode)

	r.runDefragSafetySweep(context.Background(), pool)

	updatedSource := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, updatedSource); err != nil {
		t.Fatalf("get source node after sweep: %v", err)
	}
	if updatedSource.Labels[constants.DefragSourceNodeLabel] == constants.TrueStringValue {
		t.Fatalf("stale source-node marker must clear even when evicted pod is active, labels=%v",
			updatedSource.Labels)
	}

	updatedEvictSkip := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: "node-evict-skip"}, updatedEvictSkip); err != nil {
		t.Fatalf("get evict-skip node after sweep: %v", err)
	}
	if updatedEvictSkip.Labels[constants.DefragEvictSkipNodeLabel] == constants.TrueStringValue {
		t.Fatalf("idle evict-skip marker must clear even when evicted pod is active, labels=%v",
			updatedEvictSkip.Labels)
	}

	updatedPod := &corev1.Pod{}
	if err := kubeClient.Get(context.Background(),
		types.NamespacedName{Namespace: activeEvictedPod.Namespace, Name: activeEvictedPod.Name},
		updatedPod); err != nil {
		t.Fatalf("get active evicted pod after sweep: %v", err)
	}
	if updatedPod.Labels[constants.DefragEvictedPodLabel] != constants.TrueStringValue {
		t.Fatalf("non-stale defrag-evicted pod must keep its marker, labels=%v",
			updatedPod.Labels)
	}

	guard := r.evaluateDefragGuards(context.Background(), pool)
	if guard.err != nil {
		t.Fatalf("guard error: %v", guard.err)
	}
	if !guard.blockedByEvictedPod {
		t.Fatalf("expected guard to keep reporting blockedByEvictedPod, got %+v", guard)
	}
}

func TestEvaluateDefragGuards_DoesNotMutateMarkers(t *testing.T) {
	// Guards are pure: even if we feed them stale markers (which sweep
	// would have cleaned), guard must NOT clean them itself. Otherwise the
	// sweep/guard split has no value -- callers wouldn't be able to rely on
	// "guard is read-only".
	now := time.Now()
	pool := newDefragTestPool()
	// Pin TTL to 30m so "stale enough that hasActiveDefragEvictedPods
	// returns false" is independent of the field's CRD default ("never").
	pool.Spec.NodeManagerConfig.NodeCompaction.Defrag.EvictedPodMarkerTTL = "30m"

	stalePod := newPod("stale-evicted-worker")
	stalePod.Labels = map[string]string{
		constants.DefragEvictedPodLabel: constants.TrueStringValue,
	}
	stalePod.Annotations = map[string]string{
		constants.DefragEvictedPodPoolAnnotation:  pool.Name,
		constants.DefragEvictedPodSinceAnnotation: now.Add(-2 * time.Hour).Format(time.RFC3339),
	}

	staleSourceNode := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: testDefragNodeA,
			Labels: map[string]string{
				constants.DefragSourceNodeLabel: constants.TrueStringValue,
			},
			Annotations: map[string]string{
				testDefragSourceNodePoolAnnotation:  pool.Name,
				testDefragSourceNodeSinceAnnotation: now.Add(-2 * time.Hour).Format(time.RFC3339),
			},
		},
	}

	r, kubeClient := newDefragControllerTestReconciler(t, pool, stalePod, staleSourceNode)

	guard := r.evaluateDefragGuards(context.Background(), pool)
	if guard.err != nil {
		t.Fatalf("guard error: %v", guard.err)
	}
	// Stale evicted pod -> hasActiveDefragEvictedPods correctly returns false.
	// Stale source node -> hasActiveDefragSourceNodes returns true (it does
	// not check staleness). Either way, the guard MUST NOT have written
	// anything: re-read both objects and assert markers are still present.
	updatedPod := &corev1.Pod{}
	if err := kubeClient.Get(context.Background(),
		types.NamespacedName{Namespace: stalePod.Namespace, Name: stalePod.Name},
		updatedPod); err != nil {
		t.Fatalf("get stale pod after guard: %v", err)
	}
	if updatedPod.Labels[constants.DefragEvictedPodLabel] != constants.TrueStringValue {
		t.Fatalf("guard must not clear evicted-pod marker, labels=%v", updatedPod.Labels)
	}

	updatedNode := &corev1.Node{}
	if err := kubeClient.Get(context.Background(),
		types.NamespacedName{Name: testDefragNodeA}, updatedNode); err != nil {
		t.Fatalf("get stale source node after guard: %v", err)
	}
	if updatedNode.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue {
		t.Fatalf("guard must not clear source-node marker, labels=%v", updatedNode.Labels)
	}
}

// ---- defrag monotonicity gates ----------------------------------------

// gpuFullyFreeOnNode returns a GPU whose Available == Capacity so
// countPoolGPUUsage classifies it as "free" and isGPUFullyAvailable
// returns true. Useful as fixture noise reduction in monotonicity tests.
func gpuFullyFreeOnNode(name, nodeName string) *tfv1.GPU {
	g := gpuWithUsage(name, "pool-a", "100", "10Gi", tfv1.UsedByTensorFusion)
	g.Status.NodeSelector = map[string]string{
		constants.KubernetesHostNameLabel: nodeName,
	}
	return g
}

func TestBuildDefragNodeBudgets_DropsEmptyTarget(t *testing.T) {
	// Layout: 1 source (excluded), 1 partially-used buddy, 1 fully-empty
	// pool node. The empty node MUST be filtered so defrag does not waste
	// a disruption shuffling workers onto a previously empty machine.
	const pool = "pool-a"
	source := testDefragNodeSource
	buddy := testDefragNodeBuddy
	empty := "node-empty"

	nodeGpuStore := map[string]map[string]*tfv1.GPU{
		source: {
			"src-gpu-0": gpuWithUsageOnNode("src-gpu-0", source, "50", "5Gi"),
		},
		buddy: {
			"buddy-gpu-0": gpuWithUsageOnNode("buddy-gpu-0", buddy, "60", "8Gi"),
			"buddy-gpu-1": gpuFullyFreeOnNode("buddy-gpu-1", buddy),
		},
		empty: {
			"empty-gpu-0": gpuFullyFreeOnNode("empty-gpu-0", empty),
			"empty-gpu-1": gpuFullyFreeOnNode("empty-gpu-1", empty),
		},
	}
	lister := &fakeNodeInfoLister{infos: map[string]fwk.NodeInfo{
		source: newFrameworkNodeInfo(source, nil, nil),
		buddy:  newFrameworkNodeInfo(buddy, nil, nil),
		empty:  newFrameworkNodeInfo(empty, nil, nil),
	}}

	budgets, _, _ := buildDefragNodeBudgets(pool, source, nodeGpuStore, nil, lister, nil)

	if _, ok := budgets[source]; ok {
		t.Fatalf("source node must not appear in budgets, got %v", budgets)
	}
	if _, ok := budgets[empty]; ok {
		t.Fatalf("empty pool node must be filtered from budgets, got %v", budgets)
	}
	nb, ok := budgets[buddy]
	if !ok {
		t.Fatalf("buddy node missing from budgets, got %v", budgets)
	}
	if nb.totalGPUs != 2 || nb.usedGPUs != 1 {
		t.Fatalf("buddy budget total/used = %d/%d, want 2/1", nb.totalGPUs, nb.usedGPUs)
	}
}

func TestBuildDefragNodeBudgets_ReportsDirtyFreeAndExclusions(t *testing.T) {
	// The smoking gun we want to read off production: a target with used GPUs
	// plus a free-but-unreported (Available==nil) GPU. The dirty card must be
	// tallied so "Free=0,Dirty>0" is visible, and a fully-empty node must
	// surface an exclusion reason instead of vanishing silently.
	const pool = "pool-a"
	source := testDefragNodeSource
	buddy := testDefragNodeBuddy
	empty := "node-empty"

	dirty := gpuFullyFreeOnNode("buddy-gpu-dirty", buddy)
	dirty.Status.Available = nil // present in store but status never reported

	nodeGpuStore := map[string]map[string]*tfv1.GPU{
		source: {"src-gpu-0": gpuWithUsageOnNode("src-gpu-0", source, "50", "5Gi")},
		buddy: {
			"buddy-gpu-0":     gpuWithUsageOnNode("buddy-gpu-0", buddy, "60", "8Gi"),
			"buddy-gpu-dirty": dirty,
		},
		empty: {"empty-gpu-0": gpuFullyFreeOnNode("empty-gpu-0", empty)},
	}
	lister := &fakeNodeInfoLister{infos: map[string]fwk.NodeInfo{
		source: newFrameworkNodeInfo(source, nil, nil),
		buddy:  newFrameworkNodeInfo(buddy, nil, nil),
		empty:  newFrameworkNodeInfo(empty, nil, nil),
	}}

	_, accounting, exclusions := buildDefragNodeBudgets(pool, source, nodeGpuStore, nil, lister, nil)

	var buddyAcct *defragBudgetNodeAccounting
	for i := range accounting {
		if accounting[i].Node == buddy {
			buddyAcct = &accounting[i]
		}
	}
	if buddyAcct == nil {
		t.Fatalf("buddy accounting missing, got %+v", accounting)
		return
	}
	// Only the healthy used GPU counts toward the tally; the dirty free GPU is
	// invisible to placement, so Free must be 0 while Dirty is 1.
	if buddyAcct.Total != 1 || buddyAcct.Used != 1 || buddyAcct.Free != 0 || buddyAcct.Dirty != 1 {
		t.Fatalf("buddy accounting = %+v, want total=1 used=1 free=0 dirty=1", *buddyAcct)
	}

	foundEmpty := false
	for _, e := range exclusions {
		if e.Node == empty {
			foundEmpty = true
			if !strings.Contains(e.Reason, "empty node") {
				t.Fatalf("empty exclusion reason %q missing 'empty node'", e.Reason)
			}
		}
	}
	if !foundEmpty {
		t.Fatalf("empty node exclusion missing, got %+v", exclusions)
	}
}

func TestExcludedNodesByReason_GroupsSameReasonNodes(t *testing.T) {
	diag := &defragPlacementDiagnostics{
		ExcludedNodes: []defragNodeExclusion{
			{Node: "node-b", Reason: "not in scheduler snapshot"},
			{Node: "node-a", Reason: "not in scheduler snapshot"},
			{Node: "node-c", Reason: "deletion-marked"},
		},
	}

	grouped := diag.excludedNodesByReason()

	if got := grouped["not in scheduler snapshot"]; !reflect.DeepEqual(got, []string{"node-a", "node-b"}) {
		t.Fatalf("grouped snapshot reason = %v, want sorted [node-a node-b]", got)
	}
	if got := grouped["deletion-marked"]; !reflect.DeepEqual(got, []string{"node-c"}) {
		t.Fatalf("grouped deletion-marked = %v, want [node-c]", got)
	}
}

func TestLogPodDiagnostics_GroupsRejectionsByStageAndReason(t *testing.T) {
	diag := &defragPlacementDiagnostics{
		PodDiagnostics: []*defragPodPlacementDiagnostic{
			{
				Pod: "ns/pod-a",
				Rejections: []defragTargetRejection{
					{Target: "node-2", Stage: "scheduler-infeasible", Reason: "in budget but scheduler did not return node as feasible"},
					{Target: "node-1", Stage: "scheduler-infeasible", Reason: "in budget but scheduler did not return node as feasible"},
					{Target: "node-3", Stage: "not-in-budget", Reason: "scheduler feasible node is not a defrag budget target"},
				},
			},
		},
	}

	rendered := diag.logPodDiagnostics()
	if len(rendered) != 1 {
		t.Fatalf("logPodDiagnostics() len = %d, want 1", len(rendered))
	}
	rejections, ok := rendered[0]["rejections"].(map[string][]string)
	if !ok {
		t.Fatalf("rejections field has wrong type: %T", rendered[0]["rejections"])
	}
	if got := rejections["scheduler-infeasible: in budget but scheduler did not return node as feasible"]; !reflect.DeepEqual(got, []string{"node-1", "node-2"}) {
		t.Fatalf("grouped scheduler-infeasible = %v, want sorted [node-1 node-2]", got)
	}
	if got := rejections["not-in-budget: scheduler feasible node is not a defrag budget target"]; !reflect.DeepEqual(got, []string{"node-3"}) {
		t.Fatalf("grouped not-in-budget = %v, want [node-3]", got)
	}
}

func TestBuildDefragNodeBudgets_SkipsExcludedNodeLabels(t *testing.T) {
	// Regression: NodeDeletionMark / DefragSourceNodeLabel should still be
	// filtered out independently of the new emptiness gate. A node
	// labelled as source-marker also having real usage must NOT leak in.
	const pool = "pool-a"
	source := testDefragNodeSource
	marked := "node-marked"
	nodeGpuStore := map[string]map[string]*tfv1.GPU{
		source: {"src": gpuWithUsageOnNode("src", source, "50", "5Gi")},
		marked: {"mk": gpuWithUsageOnNode("mk", marked, "60", "5Gi")},
	}
	lister := &fakeNodeInfoLister{infos: map[string]fwk.NodeInfo{
		source: newFrameworkNodeInfo(source, nil, nil),
		marked: newFrameworkNodeInfo(marked, map[string]string{
			constants.DefragSourceNodeLabel: constants.TrueStringValue,
		}, nil),
	}}
	budgets, _, _ := buildDefragNodeBudgets(pool, source, nodeGpuStore, nil, lister, nil)
	if _, ok := budgets[marked]; ok {
		t.Fatalf("DefragSourceNodeLabel must keep node out of budgets, got %v", budgets)
	}
}

func TestIsGPUFullyAvailable(t *testing.T) {
	cases := []struct {
		name string
		g    *tfv1.GPU
		want bool
	}{
		{name: "nil", g: nil, want: false},
		{name: "missing-available", g: &tfv1.GPU{Status: tfv1.GPUStatus{Capacity: &tfv1.Resource{}}}, want: false},
		{name: "missing-capacity", g: &tfv1.GPU{Status: tfv1.GPUStatus{Available: &tfv1.Resource{}}}, want: false},
		{
			name: "fully-free",
			g:    gpuWithUsage("a", "p", "100", "10Gi", tfv1.UsedByTensorFusion),
			want: true,
		},
		{
			name: "tflops-half-used",
			g:    gpuWithUsage("a", "p", "50", "10Gi", tfv1.UsedByTensorFusion),
			want: false,
		},
		{
			name: "vram-half-used",
			g:    gpuWithUsage("a", "p", "100", "5Gi", tfv1.UsedByTensorFusion),
			want: false,
		},
		{
			// Capacity is 100/10Gi from gpuWithUsage; Available 0/0 is
			// strictly less, so this is "fully used", not fully available.
			name: "fully-used",
			g:    gpuWithUsage("a", "p", "0", "0", tfv1.UsedByTensorFusion),
			want: false,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := isGPUFullyAvailable(c.g); got != c.want {
				t.Fatalf("isGPUFullyAvailable=%v, want %v", got, c.want)
			}
		})
	}
}

func TestBudgetUtilizationPercent(t *testing.T) {
	cases := []struct {
		name string
		nb   *nodeBudget
		want float64
	}{
		{name: "nil", nb: nil, want: 0},
		{name: "zero-total", nb: &nodeBudget{}, want: 0},
		{name: "half", nb: &nodeBudget{totalGPUs: 4, usedGPUs: 2}, want: 50},
		{name: "all-used", nb: &nodeBudget{totalGPUs: 3, usedGPUs: 3}, want: 100},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := budgetUtilizationPercent(c.nb); got != c.want {
				t.Fatalf("budgetUtilizationPercent=%v, want %v", got, c.want)
			}
		})
	}
}

func TestApplyGPUPlacementToBudget_TracksUsedGPUTransition(t *testing.T) {
	// Validates the dynamic-util commit path: only fully-free -> partially
	// used transitions bump usedGPUs. A second placement onto the same GPU
	// must NOT double-count.
	node := testDefragNodeBuddy
	freeGPU := gpuFullyFreeOnNode("g-free", node)
	usedGPU := gpuWithUsageOnNode("g-used", node, "50", "5Gi") // half-used baseline

	nb := &nodeBudget{
		gpus:      map[string]*tfv1.GPU{"g-free": freeGPU, "g-used": usedGPU},
		totalGPUs: 2,
		usedGPUs:  1, // matches the half-used GPU above
	}
	req := &tfv1.AllocRequest{
		Request: tfv1.Resource{Tflops: resource.MustParse("10"), Vram: resource.MustParse("1Gi")},
	}

	// First placement: lands on the fully-free GPU → usedGPUs jumps to 2.
	applyGPUPlacementToBudget(nb, []*tfv1.GPU{freeGPU}, req)
	if nb.usedGPUs != 2 {
		t.Fatalf("after first placement usedGPUs=%d, want 2", nb.usedGPUs)
	}
	if isGPUFullyAvailable(nb.gpus["g-free"]) {
		t.Fatalf("free GPU should no longer be fully available after subtract")
	}

	// Second placement on the already-used GPU: no transition, usedGPUs stays.
	applyGPUPlacementToBudget(nb, []*tfv1.GPU{usedGPU}, req)
	if nb.usedGPUs != 2 {
		t.Fatalf("second placement bumped usedGPUs to %d; commit must not double-count", nb.usedGPUs)
	}

	// Budget utilization should now report 100% (2/2 used).
	if got := budgetUtilizationPercent(nb); got != 100 {
		t.Fatalf("budgetUtilizationPercent=%v, want 100", got)
	}
}

func TestApplyGPUPlacementToBudget_NilBudgetNoop(t *testing.T) {
	// Defensive: applyGPUPlacementToBudget(nil, ...) must not panic; this
	// shape never occurs in production but keeps the helper safe for reuse.
	req := &tfv1.AllocRequest{
		Request: tfv1.Resource{Tflops: resource.MustParse("10"), Vram: resource.MustParse("1Gi")},
	}
	applyGPUPlacementToBudget(nil, []*tfv1.GPU{
		gpuWithUsage("a", "p", "100", "10Gi", tfv1.UsedByTensorFusion),
	}, req)
}

// TestTargetAcceptsAnotherWorker pins the at-cap boundary: a node whose
// current worker count equals maxWorkerPerNode must be rejected as a
// defrag target, because the real allocator's Assume() rejects on
// `>=`. Using the prior `>` comparison let defrag virtually place onto
// a full node, then real reschedule failed and left source/evicted
// markers behind.
func TestTargetAcceptsAnotherWorker(t *testing.T) {
	cases := []struct {
		name             string
		workerCount      int
		maxWorkerPerNode int
		want             bool
	}{
		{"no cap configured (max=0) always accepts", 5, 0, true},
		{"negative cap treated as no cap", 5, -1, true},
		{"below cap accepts", 1, 2, true},
		{"at cap rejects (the bug)", 2, 2, false},
		{"over cap rejects", 3, 2, false},
		{"zero workers always accepts", 0, 1, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			nb := &nodeBudget{workerCount: c.workerCount}
			if got := targetAcceptsAnotherWorker(nb, c.maxWorkerPerNode); got != c.want {
				t.Fatalf("workerCount=%d max=%d: got=%v want=%v",
					c.workerCount, c.maxWorkerPerNode, got, c.want)
			}
		})
	}
	t.Run("nil budget rejects defensively", func(t *testing.T) {
		if got := targetAcceptsAnotherWorker(nil, 2); got != false {
			t.Fatalf("nil budget: got=%v want=false", got)
		}
	})
}

// TestCleanupPerPoolState pins that pool deletion drains every per-pool
// entry from the three sync.Maps that defrag/compaction keep keyed by
// pool name. Pre-fix Reconcile only stopped writing to these maps for a
// deleted pool, so each one would slowly accumulate across pool churn.
func TestCleanupPerPoolState(t *testing.T) {
	const poolName = "test-cleanup-pool-xyz"
	req := ctrl.Request{NamespacedName: types.NamespacedName{Name: poolName}}

	jobStarted.Store(req.String(), time.Now())
	defragLastRunStats.Store(poolName, &defragRunStats{StartTime: time.Now()})
	r := &GPUPoolCompactionReconciler{}
	r.defragRunning.Store(poolName, &atomic.Bool{})

	// Sanity: all three populated.
	for _, present := range []struct {
		name string
		ok   bool
	}{
		{"jobStarted", func() bool { _, ok := jobStarted.Load(req.String()); return ok }()},
		{"defragLastRunStats", func() bool { _, ok := defragLastRunStats.Load(poolName); return ok }()},
		{"defragRunning", func() bool { _, ok := r.defragRunning.Load(poolName); return ok }()},
	} {
		if !present.ok {
			t.Fatalf("setup: %s missing before cleanup", present.name)
		}
	}

	r.cleanupPerPoolState(req)

	if _, ok := jobStarted.Load(req.String()); ok {
		t.Fatal("jobStarted not cleared after cleanupPerPoolState")
	}
	if _, ok := defragLastRunStats.Load(poolName); ok {
		t.Fatal("defragLastRunStats not cleared after cleanupPerPoolState")
	}
	if _, ok := r.defragRunning.Load(poolName); ok {
		t.Fatal("defragRunning not cleared after cleanupPerPoolState")
	}
}

// TestReconcile_IntervalGate_StillAdvancesDefrag pins the rapid-requeue
// path that the port originally broke: when jobStarted shows a recent
// compaction so the interval gate sets !needStartCompactionJob, Reconcile
// must still dispatch defrag so an active campaign can drain promptly
// (e.g., return defragActiveStepRequeue=10s). The pre-fix Reconcile
// returned ctrl.Result{RequeueAfter: nextDuration} without ever calling
// the defrag step, pinning campaigns behind a full compaction period.
func TestReconcile_IntervalGate_StillAdvancesDefrag(t *testing.T) {
	const poolName = "test-interval-gate-defrag"
	req := ctrl.Request{NamespacedName: types.NamespacedName{Name: poolName}}
	// Tests share package-level maps; isolate this test's keys.
	t.Cleanup(func() {
		jobStarted.Delete(req.String())
		defragLastRunStats.Delete(poolName)
	})

	pool := &tfv1.GPUPool{
		ObjectMeta: metav1.ObjectMeta{Name: poolName},
		Spec: tfv1.GPUPoolSpec{
			NodeManagerConfig: &tfv1.NodeManagerConfig{
				NodeCompaction: &tfv1.NodeCompaction{
					Period: "5m",
					Defrag: &tfv1.NodeDefragConfig{Enabled: true},
				},
			},
		},
	}
	r, _ := newDefragControllerTestReconciler(t, pool)

	// Interval gate: pretend compaction just ran. The pre-fix Reconcile
	// returns immediately here without calling defrag.
	jobStarted.Store(req.String(), time.Now())
	t.Cleanup(func() { jobStarted.Delete(req.String()) })

	// Stub defragStepFn so we observe the dispatch without standing up a
	// real scheduler. A 10s return mirrors defragActiveStepRequeue, the
	// value the real guard path returns when an evicted-pod marker is
	// still in flight.
	var defragCalls atomic.Int32
	r.defragStepFn = func(_ context.Context, p *tfv1.GPUPool, normal time.Duration) time.Duration {
		defragCalls.Add(1)
		if p.Name != poolName {
			t.Errorf("defrag dispatched with wrong pool: got %q want %q", p.Name, poolName)
		}
		return 10 * time.Second
	}

	result, err := r.Reconcile(context.Background(), req)
	if err != nil {
		t.Fatalf("Reconcile returned err: %v", err)
	}

	if got := defragCalls.Load(); got != 1 {
		t.Fatalf("expected defrag dispatched exactly once under interval gate, got %d", got)
	}
	if result.RequeueAfter != 10*time.Second {
		t.Fatalf("expected RequeueAfter=10s from defrag, got %s", result.RequeueAfter)
	}
}

// TestReconcile_IntervalGate_SkipsDefragOnPendingClaim pins the other
// half of the same branch: a pending GPUNodeClaim means new capacity is
// being added, so draining during expansion is wasted churn. Defrag must
// stay quiet, and Reconcile must return the normal interval requeue.
func TestReconcile_IntervalGate_SkipsDefragOnPendingClaim(t *testing.T) {
	const poolName = "test-interval-gate-pending-claim"
	req := ctrl.Request{NamespacedName: types.NamespacedName{Name: poolName}}
	t.Cleanup(func() { jobStarted.Delete(req.String()) })

	pool := &tfv1.GPUPool{
		ObjectMeta: metav1.ObjectMeta{Name: poolName},
		Spec: tfv1.GPUPoolSpec{
			NodeManagerConfig: &tfv1.NodeManagerConfig{
				NodeCompaction: &tfv1.NodeCompaction{
					Period: "5m",
					Defrag: &tfv1.NodeDefragConfig{Enabled: true},
				},
			},
		},
	}
	r, _ := newDefragControllerTestReconciler(t, pool)
	jobStarted.Store(req.String(), time.Now())

	// Mark a pending GPUNodeClaim for this pool (any non-empty entry
	// makes hasPendingClaim true).
	pendingGPUNodeStateLock.Lock()
	PendingGPUNodeClaim[poolName] = map[string]tfv1.Resource{"claim-1": {}}
	pendingGPUNodeStateLock.Unlock()
	t.Cleanup(func() {
		pendingGPUNodeStateLock.Lock()
		delete(PendingGPUNodeClaim, poolName)
		pendingGPUNodeStateLock.Unlock()
	})

	var defragCalls atomic.Int32
	r.defragStepFn = func(_ context.Context, _ *tfv1.GPUPool, _ time.Duration) time.Duration {
		defragCalls.Add(1)
		return 10 * time.Second
	}

	result, err := r.Reconcile(context.Background(), req)
	if err != nil {
		t.Fatalf("Reconcile returned err: %v", err)
	}
	if got := defragCalls.Load(); got != 0 {
		t.Fatalf("defrag must not run while a GPUNodeClaim is pending, got %d calls", got)
	}
	// Period parses to 5m; this is the only thing returned when defrag stays quiet.
	if result.RequeueAfter != 5*time.Minute {
		t.Fatalf("expected RequeueAfter=5m (NodeCompaction.Period), got %s", result.RequeueAfter)
	}
}

// ---- progressive defrag: complete plan + single-step eviction ----------

func newEvictionCountingClientset() (*clientgofake.Clientset, *int) {
	fakeClient := clientgofake.NewSimpleClientset(newDefragWorkerPDB())
	attempts := new(int)
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		*attempts++
		return true, nil, nil
	})
	return fakeClient, attempts
}

func newSharedNodeWorkloadFixture(t *testing.T) (*GPUPoolCompactionReconciler, ctrlclient.Client, *tfv1.GPUPool, *corev1.Pod, *corev1.Pod) {
	t.Helper()
	now := time.Now()
	pool := newDefragTestPool()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA, UID: "node-a-uid"}}
	gpuNode := newDefragGPUNode(testDefragNodeA)
	podA := newDefragWorkerPod("worker-a", testDefragNodeA, now.Add(-2*time.Hour))
	podB := newDefragWorkerPod("worker-b", testDefragNodeA, now.Add(-2*time.Hour))
	objects := append(newDefragNodeGPUs(testDefragNodeA), pool, node, gpuNode, podA, podB)
	r, kubeClient := newDefragControllerTestReconciler(t, objects...)
	primeAllocatorWorkerStore(t, r)
	return r, kubeClient, pool, podA, podB
}

func newDefragSourceNode(poolName string) *corev1.Node {
	return &corev1.Node{ObjectMeta: metav1.ObjectMeta{
		Name: testDefragNodeA,
		UID:  types.UID(testDefragNodeA + "-uid"),
		Labels: map[string]string{
			constants.DefragSourceNodeLabel: constants.TrueStringValue,
		},
		Annotations: map[string]string{
			constants.DefragSourceNodePoolAnnotation:  poolName,
			constants.DefragSourceNodeSinceAnnotation: time.Now().Format(time.RFC3339),
		},
	}}
}

func getDefragTestNode(t *testing.T, kubeClient ctrlclient.Client) *corev1.Node {
	t.Helper()
	node := &corev1.Node{}
	if err := kubeClient.Get(context.Background(), types.NamespacedName{Name: testDefragNodeA}, node); err != nil {
		t.Fatalf("get node %s: %v", testDefragNodeA, err)
	}
	return node
}

func TestSelectDefragEvictionPod_Deterministic(t *testing.T) {
	pods := []*corev1.Pod{
		{ObjectMeta: metav1.ObjectMeta{Namespace: "ns1", Name: "b", UID: "b"}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: "ns1", Name: "a", UID: "a"}},
	}
	got := selectDefragEvictionPod(pods)
	if got == nil || got.Name != "a" {
		t.Fatalf("selectDefragEvictionPod=%v, want pod a", got)
	}
	if selectDefragEvictionPod(nil) != nil {
		t.Fatalf("nil pods must select nil")
	}
}

func TestEvictWorkerPods_UIDPrecondition(t *testing.T) {
	pod := newDefragWorkerPod("p1", testDefragNodeA, time.Now().Add(-time.Hour))
	fakeClient := clientgofake.NewSimpleClientset()
	var captured *policyv1.Eviction
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		if ca, ok := a.(k8stesting.CreateAction); ok {
			captured, _ = ca.GetObject().(*policyv1.Eviction)
		}
		return true, nil, nil
	})
	r := newReconcilerWithFake(fakeClient)
	cand := &defragCandidate{nodeName: testDefragNodeA, workerPods: []*corev1.Pod{pod}}
	if !r.evictWorkerPods(context.Background(), &tfv1.GPUPool{}, cand, &defragRunStats{}, &errLogger{}) {
		t.Fatalf("expected eviction to succeed")
	}
	if captured == nil || captured.DeleteOptions == nil ||
		captured.DeleteOptions.Preconditions == nil || captured.DeleteOptions.Preconditions.UID == nil {
		t.Fatalf("eviction must carry a UID precondition, got %+v", captured)
	}
	if *captured.DeleteOptions.Preconditions.UID != pod.UID {
		t.Fatalf("precondition UID=%q want %q", *captured.DeleteOptions.Preconditions.UID, pod.UID)
	}
}

func TestEvictWorkerPods_TooManyRequestsKeepsSourceMarker(t *testing.T) {
	pod := newDefragWorkerPod("p1", testDefragNodeA, time.Now().Add(-time.Hour))
	fakeClient := clientgofake.NewSimpleClientset(pod)
	attempts := 0
	fakeClient.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		attempts++
		return true, nil, apierrors.NewTooManyRequestsError("simulated PDB contention")
	})
	pool := newDefragTestPool()
	r, kubeClient := newDefragControllerTestReconciler(t, pool,
		&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: testDefragNodeA}})
	r.KubeClient = fakeClient
	cand := &defragCandidate{nodeName: testDefragNodeA, workerPods: []*corev1.Pod{pod}}
	if r.evictWorkerPods(context.Background(), pool, cand, &defragRunStats{}, &errLogger{}) {
		t.Fatalf("429 must not report eviction success")
	}
	if attempts != 1 {
		t.Fatalf("attempts=%d want 1", attempts)
	}
	node := getDefragTestNode(t, kubeClient)
	if node.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue {
		t.Fatalf("source marker must be kept on a retryable error, labels=%v", node.Labels)
	}
	if node.Labels[constants.DefragEvictSkipNodeLabel] == constants.TrueStringValue {
		t.Fatalf("429 must not mark the node evict-skip")
	}
}

func TestProcessDefragCandidate_NoCompletePlan_NeverEvicts(t *testing.T) {
	r, kubeClient, pool, podA, podB := newSharedNodeWorkloadFixture(t)
	kubeFake, attempts := newEvictionCountingClientset()
	r.KubeClient = kubeFake
	r.defragSimulate = func(context.Context, *tfv1.GPUPool, *defragCandidate, int) (bool, *defragPlacementDiagnostics, error) {
		return false, nil, nil
	}
	cand := &defragCandidate{nodeName: testDefragNodeA, workerPods: []*corev1.Pod{podA, podB}}
	outcome := r.processDefragCandidate(context.Background(), pool, cand, 0, &defragRunStats{})
	if outcome != defragCandidateSkipped {
		t.Fatalf("outcome=%v want skipped when no complete plan exists", outcome)
	}
	if *attempts != 0 {
		t.Fatalf("evictions=%d want 0: A must not move when B has no landing", *attempts)
	}
	node := getDefragTestNode(t, kubeClient)
	if node.Labels[constants.DefragSourceNodeLabel] == constants.TrueStringValue {
		t.Fatalf("source marker must not be set when nothing was evicted")
	}
}

func TestProcessDefragCandidate_CompletePlan_EvictsOnlyFirstPod(t *testing.T) {
	r, kubeClient, pool, podA, podB := newSharedNodeWorkloadFixture(t)
	kubeFake, attempts := newEvictionCountingClientset()
	r.KubeClient = kubeFake
	r.defragSimulate = func(context.Context, *tfv1.GPUPool, *defragCandidate, int) (bool, *defragPlacementDiagnostics, error) {
		return true, nil, nil
	}
	cand := &defragCandidate{nodeName: testDefragNodeA, workerPods: []*corev1.Pod{podA, podB}}
	stats := &defragRunStats{}
	outcome := r.processDefragCandidate(context.Background(), pool, cand, 0, stats)
	if outcome != defragCandidateEvicted {
		t.Fatalf("outcome=%v want evicted", outcome)
	}
	if *attempts != 1 || stats.EvictedPods != 1 {
		t.Fatalf("attempts=%d evicted=%d want exactly 1 (single-step)", *attempts, stats.EvictedPods)
	}
	node := getDefragTestNode(t, kubeClient)
	if node.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue {
		t.Fatalf("source marker must be set after an accepted eviction")
	}
}

func TestProcessDefragCandidate_RetryableEviction_KeepsSourceMarker(t *testing.T) {
	r, kubeClient, pool, podA, podB := newSharedNodeWorkloadFixture(t)
	kubeFake := clientgofake.NewSimpleClientset(newDefragWorkerPDB())
	attempts := 0
	kubeFake.PrependReactor("create", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != testEvictionSubresource {
			return false, nil, nil
		}
		attempts++
		return true, nil, apierrors.NewTooManyRequestsError("simulated PDB contention")
	})
	r.KubeClient = kubeFake
	r.defragSimulate = func(context.Context, *tfv1.GPUPool, *defragCandidate, int) (bool, *defragPlacementDiagnostics, error) {
		return true, nil, nil
	}
	cand := &defragCandidate{nodeName: testDefragNodeA, workerPods: []*corev1.Pod{podA, podB}}
	outcome := r.processDefragCandidate(context.Background(), pool, cand, 0, &defragRunStats{})
	if outcome != defragCandidateAborted {
		t.Fatalf("outcome=%v want aborted on 429", outcome)
	}
	if attempts != 1 {
		t.Fatalf("attempts=%d want 1", attempts)
	}
	node := getDefragTestNode(t, kubeClient)
	if node.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue {
		t.Fatalf("source marker must be kept on 429")
	}
	if node.Labels[constants.DefragEvictSkipNodeLabel] == constants.TrueStringValue {
		t.Fatalf("429 must not mark evict-skip")
	}
}

func TestContinueActiveDefragSourceNode_WaitsForInFlightEviction(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := newDefragSourceNode(pool.Name)
	worker := newDefragWorkerPod("worker-b", testDefragNodeA, now.Add(-2*time.Hour))
	evicted := newDefragWorkerPod("worker-a", testDefragNodeA, now.Add(-time.Hour))
	evicted.Labels[constants.DefragEvictedPodLabel] = constants.TrueStringValue
	evicted.Annotations[constants.DefragEvictedPodPoolAnnotation] = pool.Name
	r, _ := newDefragControllerTestReconciler(t, pool, node, worker, evicted)
	r.Scheduler = &k8sscheduler.Scheduler{}
	kubeFake, attempts := newEvictionCountingClientset()
	r.KubeClient = kubeFake

	if !r.continueActiveDefragSourceNode(context.Background(), pool) {
		t.Fatalf("active source node must be handled")
	}
	if *attempts != 0 {
		t.Fatalf("must wait for the in-flight eviction before evicting the next pod")
	}
}

func TestContinueActiveDefragSourceNode_EvictsNextPod(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := newDefragSourceNode(pool.Name)
	gpuNode := newDefragGPUNode(testDefragNodeA)
	podB := newDefragWorkerPod("worker-b", testDefragNodeA, now.Add(-2*time.Hour))
	objects := append(newDefragNodeGPUs(testDefragNodeA), pool, node, gpuNode, podB)
	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.Scheduler = &k8sscheduler.Scheduler{}
	primeAllocatorWorkerStore(t, r)
	r.defragSimulate = func(context.Context, *tfv1.GPUPool, *defragCandidate, int) (bool, *defragPlacementDiagnostics, error) {
		return true, nil, nil
	}
	kubeFake, attempts := newEvictionCountingClientset()
	r.KubeClient = kubeFake

	if !r.continueActiveDefragSourceNode(context.Background(), pool) {
		t.Fatalf("active source node must be handled")
	}
	if *attempts != 1 {
		t.Fatalf("attempts=%d want exactly 1 (next single step)", *attempts)
	}
}

func TestContinueActiveDefragSourceNode_WaitsForTerminatingWorker(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := newDefragSourceNode(pool.Name)
	terminating := newDefragWorkerPod("worker-a", testDefragNodeA, now.Add(-2*time.Hour))
	terminating.Finalizers = []string{"test/finalizer"}
	terminating.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	live := newDefragWorkerPod("worker-b", testDefragNodeA, now.Add(-2*time.Hour))
	r, _ := newDefragControllerTestReconciler(t, pool, node, terminating, live)
	r.Scheduler = &k8sscheduler.Scheduler{}
	kubeFake, attempts := newEvictionCountingClientset()
	r.KubeClient = kubeFake

	if !r.continueActiveDefragSourceNode(context.Background(), pool) {
		t.Fatalf("a terminating worker means an eviction is likely in flight: must wait, not report progress")
	}
	if *attempts != 0 {
		t.Fatalf("must not start a second eviction while one worker is Terminating")
	}
}

func TestContinueActiveDefragSourceNode_NoProgressReturnsFalse(t *testing.T) {
	now := time.Now()
	pool := newDefragTestPool()
	node := newDefragSourceNode(pool.Name)
	gpuNode := newDefragGPUNode(testDefragNodeA)
	podB := newDefragWorkerPod("worker-b", testDefragNodeA, now.Add(-2*time.Hour))
	objects := append(newDefragNodeGPUs(testDefragNodeA), pool, node, gpuNode, podB)
	r, _ := newDefragControllerTestReconciler(t, objects...)
	r.Scheduler = &k8sscheduler.Scheduler{}
	primeAllocatorWorkerStore(t, r)
	// No complete plan: the continuation must report "no progress" so the
	// normal guard path (and the marker TTL sweep) takes over.
	r.defragSimulate = func(context.Context, *tfv1.GPUPool, *defragCandidate, int) (bool, *defragPlacementDiagnostics, error) {
		return false, nil, nil
	}
	kubeFake, attempts := newEvictionCountingClientset()
	r.KubeClient = kubeFake

	if r.continueActiveDefragSourceNode(context.Background(), pool) {
		t.Fatalf("no complete plan must not be reported as handled progress")
	}
	if *attempts != 0 {
		t.Fatalf("attempts=%d want 0", *attempts)
	}
}

func TestContinueActiveDefragSourceNode_NoMarkerNotHandled(t *testing.T) {
	pool := newDefragTestPool()
	worker := newDefragWorkerPod("worker-b", testDefragNodeA, time.Now().Add(-2*time.Hour))
	r, _ := newDefragControllerTestReconciler(t, pool, worker)
	kubeFake, attempts := newEvictionCountingClientset()
	r.KubeClient = kubeFake

	if r.continueActiveDefragSourceNode(context.Background(), pool) {
		t.Fatalf("no source marker means no continuation to advance")
	}
	if *attempts != 0 {
		t.Fatalf("attempts=%d want 0", *attempts)
	}
}

func TestCleanupStaleDefragSourceMarkers_KeepsMarkerWhileWorkerTerminating(t *testing.T) {
	pool := newDefragTestPool()
	node := newDefragSourceNode(pool.Name)
	terminating := newDefragWorkerPod("worker-b", testDefragNodeA, time.Now().Add(-2*time.Hour))
	terminating.Finalizers = []string{"test/finalizer"}
	terminating.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	r, kubeClient := newDefragControllerTestReconciler(t, pool, node, terminating)

	r.runDefragSafetySweep(context.Background(), pool)

	updated := getDefragTestNode(t, kubeClient)
	if updated.Labels[constants.DefragSourceNodeLabel] != constants.TrueStringValue {
		t.Fatalf("marker must stay while a worker is still Terminating, labels=%v", updated.Labels)
	}
}

// These tests use the same seam as defrag placement: a scheduler NodeInfo
// containing existing Pods, a virtual candidate Pod, and the virtual
// allocatable check. They reproduce the mixed v1/v2 resource shape without a
// live scheduler or API server.
func TestDefragMixedV1V2LegacyIndexResourceReproduction(t *testing.T) {
	legacy := corev1.ResourceName(constants.PodIndexAnnotation)
	index0 := corev1.ResourceName(constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0")
	index1 := corev1.ResourceName(constants.PodIndexAnnotation + constants.PodIndexDelimiter + "1")

	cases := []struct {
		name             string
		allocatable      corev1.ResourceList
		existingRequests []corev1.ResourceList
		candidateRequest corev1.ResourceList
		wantFit          bool
		wantReason       string
	}{
		{
			name:             "v2 candidate coexists with one running v1 worker",
			allocatable:      newV2IndexAllocatable("0"),
			existingRequests: []corev1.ResourceList{{legacy: resource.MustParse("1")}},
			candidateRequest: corev1.ResourceList{index1: resource.MustParse("1")},
			wantFit:          true,
		},
		{
			name:        "v2 candidate coexists with three running v1 workers",
			allocatable: newV2IndexAllocatable("0"),
			existingRequests: []corev1.ResourceList{
				{legacy: resource.MustParse("1")}, {legacy: resource.MustParse("1")}, {legacy: resource.MustParse("1")},
			},
			candidateRequest: corev1.ResourceList{index1: resource.MustParse("1")},
			wantFit:          true,
		},
		{
			name:             "v1 candidate can be recreated on a v2 target",
			allocatable:      newV2IndexAllocatable("0"),
			existingRequests: []corev1.ResourceList{{legacy: resource.MustParse("1")}},
			candidateRequest: corev1.ResourceList{legacy: resource.MustParse("1")},
			wantFit:          true,
		},
		{
			name:        "v1 candidate can be recreated on c34 v2 target",
			allocatable: newV2IndexAllocatable("0"),
			existingRequests: []corev1.ResourceList{
				{legacy: resource.MustParse("1")}, {legacy: resource.MustParse("1")}, {legacy: resource.MustParse("1")},
			},
			candidateRequest: corev1.ResourceList{legacy: resource.MustParse("1")},
			wantFit:          true,
		},
		{
			name:             "mixed v1 and v2 resources fit when legacy capacity is retained",
			allocatable:      newV2IndexAllocatable("512"),
			existingRequests: []corev1.ResourceList{{legacy: resource.MustParse("1")}},
			candidateRequest: corev1.ResourceList{index1: resource.MustParse("1")},
			wantFit:          true,
		},
		{
			name:             "v2-only node accepts v2 candidate",
			allocatable:      newV2IndexAllocatable(""),
			existingRequests: []corev1.ResourceList{{index0: resource.MustParse("8")}},
			candidateRequest: corev1.ResourceList{index1: resource.MustParse("1")},
			wantFit:          true,
		},
		{
			name:        "v2 candidate is rejected when its replacement bucket is unknown",
			allocatable: newV2IndexAllocatable(""),
			existingRequests: []corev1.ResourceList{
				{index0: resource.MustParse("28")},
				{index1: resource.MustParse("36")},
			},
			candidateRequest: corev1.ResourceList{index0: resource.MustParse("1")},
			wantFit:          false,
			wantReason:       "tensor-fusion.ai/index_1 requested=44 allocatable=36",
		},
		{
			name:             "v2 bucket overcommit is still rejected",
			allocatable:      corev1.ResourceList{index1: resource.MustParse("36")},
			existingRequests: []corev1.ResourceList{{index1: resource.MustParse("36")}},
			candidateRequest: corev1.ResourceList{index1: resource.MustParse("1")},
			wantFit:          false,
			wantReason:       "tensor-fusion.ai/index_1 requested=37 allocatable=36",
		},
		{
			name:             "missing legacy allocatable is tolerated on a v2 target",
			allocatable:      newV2IndexAllocatable(""),
			existingRequests: []corev1.ResourceList{{legacy: resource.MustParse("1")}},
			candidateRequest: corev1.ResourceList{index1: resource.MustParse("1")},
			wantFit:          true,
		},
		{
			name:        "unknown replacement bucket is rejected when one v2 bucket is full",
			allocatable: newV2IndexAllocatable("0"),
			existingRequests: []corev1.ResourceList{
				{index0: resource.MustParse("28")},
				{index1: resource.MustParse("36")},
			},
			candidateRequest: corev1.ResourceList{legacy: resource.MustParse("1")},
			wantFit:          false,
			wantReason:       "tensor-fusion.ai/index_1 requested=44 allocatable=36",
		},
		{
			name:             "v1 candidate fits a v1 target",
			allocatable:      corev1.ResourceList{legacy: resource.MustParse("512")},
			existingRequests: []corev1.ResourceList{{legacy: resource.MustParse("1")}},
			candidateRequest: corev1.ResourceList{legacy: resource.MustParse("1")},
			wantFit:          true,
		},
		{
			name:             "v2 candidate does not fit a v1-only target",
			allocatable:      corev1.ResourceList{legacy: resource.MustParse("512")},
			candidateRequest: corev1.ResourceList{index1: resource.MustParse("1")},
			wantFit:          false,
			wantReason:       "tensor-fusion.ai/index_1 requested=1 allocatable=0",
		},
		{
			name:             "partial v2 target does not accept a legacy candidate",
			allocatable:      corev1.ResourceList{legacy: resource.MustParse("0"), index0: resource.MustParse("36")},
			candidateRequest: corev1.ResourceList{legacy: resource.MustParse("1")},
			wantFit:          false,
			wantReason:       "tensor-fusion.ai/index requested=1 allocatable=0",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			target := newFrameworkNodeInfo("target", nil, tc.allocatable)
			for i, requests := range tc.existingRequests {
				addResourceRequestPodToNodeInfo(t, target, "existing-"+strconv.Itoa(i), requests)
			}

			candidatePod := newResourceRequestPod("candidate", tc.candidateRequest)
			candidateInfo, err := framework.NewPodInfo(candidatePod)
			if err != nil {
				t.Fatalf("build candidate PodInfo: %v", err)
			}
			simulationPod, simulationInfo := prepareDefragPodForTarget(candidatePod, candidateInfo, target)
			if simulationPod == nil || simulationInfo == nil {
				t.Fatal("simulation Pod or PodInfo is nil")
			}
			virtual := cloneNodeInfoWithVirtualPod(target, simulationInfo)
			gotFit, reason := virtualNodeAllocatableReason(virtual)
			if gotFit != tc.wantFit {
				t.Fatalf("fit=%v reason=%q want fit=%v", gotFit, reason, tc.wantFit)
			}
			if tc.wantReason != "" && !strings.Contains(reason, tc.wantReason) {
				t.Fatalf("reason=%q does not contain %q", reason, tc.wantReason)
			}
		})
	}
}

// The generic clone only clears placement state. Resource normalization is
// deliberately target-specific and is performed by prepareDefragPodForTarget.
func TestPrepareDefragPodForTarget_NormalizesLegacyClaim(t *testing.T) {
	legacy := corev1.ResourceName(constants.PodIndexAnnotation)
	pod := newResourceRequestPod("legacy-worker", corev1.ResourceList{legacy: resource.MustParse("1")})
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatalf("build PodInfo: %v", err)
	}
	v2Target := newFrameworkNodeInfo("v2-target", nil, newV2IndexAllocatable(""))

	got, gotInfo := prepareDefragPodForTarget(pod, podInfo, v2Target)
	if gotInfo == nil {
		t.Fatal("expected normalized PodInfo")
	}
	if _, exists := got.Spec.Containers[0].Resources.Requests[legacy]; exists {
		t.Fatalf("legacy request was not removed: %v", got.Spec.Containers[0].Resources.Requests)
	}
	for i := 0; i < constants.IndexKeyLength; i++ {
		indexResource := v2PodIndexResource(i)
		indexQty := got.Spec.Containers[0].Resources.Requests[indexResource]
		if indexQty.Value() != int64(constants.IndexModLength) {
			t.Fatalf("v2 request %s=%s want %d", indexResource, indexQty.String(), constants.IndexModLength)
		}
	}

	v1Target := newFrameworkNodeInfo("v1-target", nil, corev1.ResourceList{legacy: resource.MustParse("512")})
	unchanged, _ := prepareDefragPodForTarget(pod, podInfo, v1Target)
	if _, exists := unchanged.Spec.Containers[0].Resources.Requests[legacy]; !exists {
		t.Fatal("legacy request should be retained for a v1-only target")
	}
}

func TestPrepareDefragPodForTarget_NormalizesExistingV2ClaimForUnknownReplacementBucket(t *testing.T) {
	legacy := corev1.ResourceName(constants.PodIndexAnnotation)
	index1 := v2PodIndexResource(1)
	pod := newResourceRequestPod("mixed-worker", corev1.ResourceList{
		legacy: resource.MustParse("1"), index1: resource.MustParse("1"),
	})
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatalf("build PodInfo: %v", err)
	}
	target := newFrameworkNodeInfo("v2-target", nil, newV2IndexAllocatable(""))

	got, _ := prepareDefragPodForTarget(pod, podInfo, target)
	requests := got.Spec.Containers[0].Resources.Requests
	if _, exists := requests[legacy]; exists {
		t.Fatalf("legacy request was not removed: %v", requests)
	}
	for i := 0; i < constants.IndexKeyLength; i++ {
		indexResource := v2PodIndexResource(i)
		indexQty := requests[indexResource]
		if indexQty.Value() != int64(constants.IndexModLength) {
			t.Fatalf("v2 request %s=%s want %d", indexResource, indexQty.String(), constants.IndexModLength)
		}
	}
}

func TestPrepareDefragPodForTarget_NormalizesSplitClaimsForUnknownReplacementBucket(t *testing.T) {
	legacy := corev1.ResourceName(constants.PodIndexAnnotation)
	index1 := v2PodIndexResource(1)
	pod := newResourceRequestPod("split-claims", corev1.ResourceList{legacy: resource.MustParse("1")})
	pod.Spec.Containers[0].Resources.Requests = corev1.ResourceList{legacy: resource.MustParse("1")}
	pod.Spec.Containers[0].Resources.Limits = corev1.ResourceList{index1: resource.MustParse("1")}
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatalf("build PodInfo: %v", err)
	}

	got, _ := prepareDefragPodForTarget(pod, podInfo, newFrameworkNodeInfo("v2-target", nil, newV2IndexAllocatable("")))
	requests := got.Spec.Containers[0].Resources.Requests
	for i := 0; i < constants.IndexKeyLength; i++ {
		indexResource := v2PodIndexResource(i)
		indexQty := requests[indexResource]
		if indexQty.Value() != int64(constants.IndexModLength) {
			t.Fatalf("v2 request %s=%s want %d", indexResource, indexQty.String(), constants.IndexModLength)
		}
	}
	if _, exists := got.Spec.Containers[0].Resources.Limits[index1]; !exists {
		t.Fatalf("v2 claim was lost from limits: %v", got.Spec.Containers[0].Resources.Limits)
	}
}

func TestPrepareDefragPodForTarget_NormalizesV2ClaimAcrossContainers(t *testing.T) {
	legacy := corev1.ResourceName(constants.PodIndexAnnotation)
	index1 := v2PodIndexResource(1)
	pod := newResourceRequestPod("cross-container", corev1.ResourceList{legacy: resource.MustParse("1")})
	pod.Spec.Containers = append(pod.Spec.Containers, corev1.Container{
		Name: "v2-worker",
		Resources: corev1.ResourceRequirements{
			Requests: corev1.ResourceList{index1: resource.MustParse("1")},
			Limits:   corev1.ResourceList{index1: resource.MustParse("1")},
		},
	})
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatalf("build PodInfo: %v", err)
	}

	got, _ := prepareDefragPodForTarget(pod, podInfo, newFrameworkNodeInfo("v2-target", nil, newV2IndexAllocatable("")))
	requests := got.Spec.Containers[0].Resources.Requests
	if _, exists := requests[legacy]; exists {
		t.Fatalf("legacy claim was not removed: %v", requests)
	}
	for i := 0; i < constants.IndexKeyLength; i++ {
		indexResource := v2PodIndexResource(i)
		indexQty := requests[indexResource]
		if indexQty.Value() != int64(constants.IndexModLength) {
			t.Fatalf("v2 request %s=%s want %d", indexResource, indexQty.String(), constants.IndexModLength)
		}
	}
}

func TestStripDefragIndexResourcesForDiscovery(t *testing.T) {
	pod := newResourceRequestPod("discovery", corev1.ResourceList{
		corev1.ResourceName(constants.PodIndexAnnotation): resource.MustParse("1"),
		v2PodIndexResource(1):                             resource.MustParse("1"),
	})
	pod.Spec.Containers[0].Resources.Requests[corev1.ResourceCPU] = resource.MustParse("1")
	got := stripDefragIndexResources(pod)
	requests := got.Spec.Containers[0].Resources.Requests
	cpu := requests[corev1.ResourceCPU]
	if len(requests) != 1 || cpu.Value() != 1 {
		t.Fatalf("discovery resources=%v want only CPU request", requests)
	}
	if len(pod.Spec.Containers[0].Resources.Requests) != 3 {
		t.Fatalf("source Pod was mutated: %v", pod.Spec.Containers[0].Resources.Requests)
	}
}

func TestCloneAsUnscheduledWorker_PreservesV1V2ClaimsAndSchedulingConstraints(t *testing.T) {
	legacy := corev1.ResourceName(constants.PodIndexAnnotation)
	index1 := corev1.ResourceName(constants.PodIndexAnnotation + constants.PodIndexDelimiter + "1")
	pod := newResourceRequestPod("mixed-worker", corev1.ResourceList{
		legacy: resource.MustParse("1"), index1: resource.MustParse("1"),
	})
	pod.Spec.NodeName = "source-node"
	pod.Spec.NodeSelector = map[string]string{
		constants.Domain + "/defrag-test-placement": "run-20260916-01",
	}

	got := cloneAsUnscheduledWorker(pod)
	if got.Spec.NodeName != "" {
		t.Fatalf("NodeName=%q want empty", got.Spec.NodeName)
	}
	if got.Spec.NodeSelector[constants.Domain+"/defrag-test-placement"] != "run-20260916-01" {
		t.Fatalf("nodeSelector was not preserved: %v", got.Spec.NodeSelector)
	}
	requests := got.Spec.Containers[0].Resources.Requests
	legacyQty := requests[legacy]
	index1Qty := requests[index1]
	if legacyQty.Value() != 1 || index1Qty.Value() != 1 {
		t.Fatalf("resource claims changed during clone: %v", requests)
	}
}

func newV2IndexAllocatable(legacyCapacity string) corev1.ResourceList {
	allocatable := make(corev1.ResourceList, constants.IndexKeyLength+1)
	if legacyCapacity != "" {
		allocatable[corev1.ResourceName(constants.PodIndexAnnotation)] = resource.MustParse(legacyCapacity)
	}
	for i := 0; i < constants.IndexKeyLength; i++ {
		allocatable[v2PodIndexResource(i)] = resource.MustParse("36")
	}
	return allocatable
}

func newResourceRequestPod(name string, requests corev1.ResourceList) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: "ns1", Name: name},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: "worker",
			Resources: corev1.ResourceRequirements{
				Requests: requests,
				Limits:   requests,
			},
		}}},
	}
}

func addResourceRequestPodToNodeInfo(t *testing.T, nodeInfo fwk.NodeInfo, name string, requests corev1.ResourceList) {
	t.Helper()
	podInfo, err := framework.NewPodInfo(newResourceRequestPod(name, requests))
	if err != nil {
		t.Fatalf("build existing PodInfo: %v", err)
	}
	nodeInfo.AddPodInfo(podInfo)
}

func TestSimulateSchedulingFilterDetailCloneIsIndependent(t *testing.T) {
	original := &gpuallocator.SimulateSchedulingFilterDetail{
		FilterStageDetails: []filter.FilterDetail{{
			FilterName: "gpu",
			Before:     []string{"gpu-a"},
			After:      []string{"gpu-b"},
		}},
	}
	clone := original.Clone().(*gpuallocator.SimulateSchedulingFilterDetail)
	clone.FilterStageDetails[0].Before[0] = "changed"
	clone.FilterStageDetails[0].After[0] = "changed"
	clone.FilterStageDetails = append(clone.FilterStageDetails, filter.FilterDetail{FilterName: "extra"})

	if original.FilterStageDetails[0].Before[0] != "gpu-a" || original.FilterStageDetails[0].After[0] != "gpu-b" {
		t.Fatalf("clone mutated original details: %+v", original.FilterStageDetails)
	}
	if len(original.FilterStageDetails) != 1 {
		t.Fatalf("clone append mutated original slice: %+v", original.FilterStageDetails)
	}
}

// ---- compile-time sanity check ----------------------------------------
var _ = errors.New
var _ = fmt.Errorf
var _ ctrl.Result
