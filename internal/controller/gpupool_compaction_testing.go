package controller

import (
	"context"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/robfig/cron/v3"
)

// The methods below let a test outside this package (test/sched, which runs
// the real scheduler against an API server) drive one pass of each compaction
// strategy without waiting for the compaction period or the defrag cron
// window. Production code does not call them.

// RunNodeCompactionForTesting runs one pass of Strategy #1, the reclamation of
// empty nodes.
func (r *GPUPoolCompactionReconciler) RunNodeCompactionForTesting(ctx context.Context, pool *tfv1.GPUPool) error {
	return r.checkNodeCompaction(ctx, pool)
}

// RunDefragStepForTesting runs one step of Strategy #2 as a campaign that
// starts now, and reports whether it evicted a worker. The cron window and
// the guards of maybeRunDefragStep are not evaluated.
func (r *GPUPoolCompactionReconciler) RunDefragStepForTesting(ctx context.Context, pool *tfv1.GPUPool) bool {
	if r.markDeletionNodes == nil {
		r.markDeletionNodes = make(map[string]compactionNodeMarker)
	}
	r.defragParser = cron.NewParser(cron.Minute | cron.Hour | cron.Dom | cron.Month | cron.Dow)
	return r.runDefragStep(ctx, pool.DeepCopy(), time.Now()).evictedNode
}

// SetReservedReplacementMinWindowForTesting changes how much of the defrag
// window must be left for a replacement node to be requested, and returns a
// function that restores it. A test context usually ends within minutes.
func SetReservedReplacementMinWindowForTesting(window time.Duration) func() {
	old := reservedReplacementMinWindow
	reservedReplacementMinWindow = window
	return func() { reservedReplacementMinWindow = old }
}
