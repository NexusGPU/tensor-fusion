package utils

import "testing"

func TestNodeCapacityType(t *testing.T) {
	const label = "karpenter.sh/capacity-type"
	cases := []struct {
		name     string
		labels   map[string]string
		want     string
		reserved bool
		rank     int
	}{
		{name: "nil labels", labels: nil, want: "", rank: 0},
		{name: "no capacity type label", labels: map[string]string{"foo": "bar"}, want: "", rank: 0},
		{name: "on-demand", labels: map[string]string{label: "on-demand"}, want: NodeCapacityTypeOnDemand, rank: 0},
		{name: "spot", labels: map[string]string{label: "spot"}, want: NodeCapacityTypeSpot, rank: 1},
		{name: "reserved", labels: map[string]string{label: "reserved"}, want: NodeCapacityTypeReserved, reserved: true, rank: 2},
		{name: "case and spaces", labels: map[string]string{label: " Reserved "}, want: NodeCapacityTypeReserved, reserved: true, rank: 2},
		{name: "unknown value ranks with on-demand", labels: map[string]string{label: "capacity-block"}, want: "capacity-block", rank: 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := NodeCapacityType(tc.labels); got != tc.want {
				t.Errorf("NodeCapacityType = %q, want %q", got, tc.want)
			}
			if got := IsReservedCapacityNode(tc.labels); got != tc.reserved {
				t.Errorf("IsReservedCapacityNode = %t, want %t", got, tc.reserved)
			}
			if got := NodeReclaimRank(tc.labels); got != tc.rank {
				t.Errorf("NodeReclaimRank = %d, want %d", got, tc.rank)
			}
		})
	}
}

func TestIsHourlyBilledNode(t *testing.T) {
	for capacityType, want := range map[string]bool{
		"on-demand": true, "spot": true, "On-Demand": true, "reserved": false, "": false, "other": false,
	} {
		labels := map[string]string{"karpenter.sh/capacity-type": capacityType}
		if got := IsHourlyBilledNode(labels); got != want {
			t.Errorf("IsHourlyBilledNode(%q) = %v, want %v", capacityType, got, want)
		}
	}
	if IsHourlyBilledNode(nil) {
		t.Errorf("a node without labels is not known to be billed by the hour")
	}
}
