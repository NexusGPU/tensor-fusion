package utils

import (
	"strings"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
)

// Capacity types as the karpenter.sh/capacity-type node label spells them.
const (
	NodeCapacityTypeOnDemand = "on-demand"
	NodeCapacityTypeSpot     = "spot"
	NodeCapacityTypeReserved = "reserved"
)

// NodeCapacityType returns how a node is bought, read from the
// karpenter.sh/capacity-type label of a Node, NodeClaim or GPUNode (the GPUNode
// mirrors the label of its Node). It is "" for a node without the label, such
// as an on-premises node or one that Karpenter does not manage.
func NodeCapacityType(labels map[string]string) string {
	return strings.ToLower(strings.TrimSpace(labels[string(tfv1.NodeRequirementKeyCapacityType)]))
}

// IsReservedCapacityNode reports whether the node runs on reserved capacity.
// Reserved capacity is paid for whether it is used or not, so workloads are
// placed on it first and it is given up last.
func IsReservedCapacityNode(labels map[string]string) bool {
	return NodeCapacityType(labels) == NodeCapacityTypeReserved
}

// IsHourlyBilledNode reports whether the node is known to be billed for the
// time it exists: on-demand or spot. A node without the label is not: it may
// be an on-premises machine, and nothing is saved by emptying it.
func IsHourlyBilledNode(labels map[string]string) bool {
	switch NodeCapacityType(labels) {
	case NodeCapacityTypeOnDemand, NodeCapacityTypeSpot:
		return true
	default:
		return false
	}
}

// NodeReclaimRank orders nodes for reclamation: the lower the rank, the
// earlier the node is given up. Nodes billed by the hour go first, spot nodes
// next (they are cheaper to keep), and reserved nodes last, as releasing one
// saves nothing. A node without the label ranks with on-demand, so a cluster
// that does not use the label keeps its order.
func NodeReclaimRank(labels map[string]string) int {
	switch NodeCapacityType(labels) {
	case NodeCapacityTypeReserved:
		return 2
	case NodeCapacityTypeSpot:
		return 1
	default:
		return 0
	}
}
