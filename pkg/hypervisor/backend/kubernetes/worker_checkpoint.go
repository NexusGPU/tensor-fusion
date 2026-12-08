package kubernetes

import (
	"os"
	"slices"
	"strings"

	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"
	pluginapi "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
	"k8s.io/kubernetes/pkg/kubelet/cm/devicemanager/checkpoint"
)

type checkpointedWorker struct {
	Confirmed     bool
	NvidiaDevices []string // deduplicated GPU-<uuid> values observed in AllocResp Envs
}

// loadCheckpointEntries reads, parses, and verifies kubelet's device-plugin
// checkpoint file, returning its PodDevicesEntry slice.
func loadCheckpointEntries(checkpointPath string) ([]checkpoint.PodDevicesEntry, error) {
	data, err := os.ReadFile(checkpointPath)
	if err != nil {
		return nil, err
	}
	state := checkpoint.New(nil, nil)
	if err := state.UnmarshalCheckpoint(data); err != nil {
		return nil, err
	}
	if err := state.VerifyChecksum(); err != nil {
		return nil, err
	}
	entries, _ := state.GetData()
	return entries, nil
}

// checkpointedWorkers reads successful device-plugin allocations by Pod UID.
// Pod names and the synthetic index count can be reused and are not identities.
func (b *KubeletBackend) checkpointedWorkers() map[string]checkpointedWorker {
	if b.checkpointPath == "" {
		return nil
	}
	entries, err := loadCheckpointEntries(b.checkpointPath)
	if err != nil {
		if os.IsNotExist(err) {
			klog.V(4).Infof("Worker allocation checkpoint unavailable: %v", err)
		} else {
			klog.Errorf("Failed to read worker allocation checkpoint: %v", err)
		}
		return nil
	}
	confirmed := make(map[string]checkpointedWorker)
	for _, entry := range entries {
		if entry.ResourceName != constants.PodIndexAnnotation &&
			!strings.HasPrefix(entry.ResourceName, constants.PodIndexAnnotation+constants.PodIndexDelimiter) {
			continue
		}
		if entry.PodUID == "" || len(entry.AllocResp) == 0 || entry.DeviceIDs.Devices().Len() == 0 {
			continue
		}
		response := &pluginapi.ContainerAllocateResponse{}
		if err := proto.Unmarshal(entry.AllocResp, response); err != nil {
			klog.Errorf("Invalid device allocation response for Pod UID %s: %v", entry.PodUID, err)
			continue
		}
		record := confirmed[entry.PodUID]
		record.Confirmed = true
		for _, gpuUUID := range parseCheckpointNvidiaDevices(response.Envs) {
			if !slices.ContainsFunc(record.NvidiaDevices, func(existing string) bool {
				return strings.EqualFold(existing, gpuUUID)
			}) {
				record.NvidiaDevices = append(record.NvidiaDevices, gpuUUID)
			}
		}
		confirmed[entry.PodUID] = record
	}
	return confirmed
}

// parseCheckpointNvidiaDevices extracts canonical GPU-<uuid> device identifiers
// from NVIDIA_VISIBLE_DEVICES in a checkpointed ContainerAllocateResponse.
// Legacy v1 responses (missing NVIDIA_VISIBLE_DEVICES), MIG identifiers, bare
// indices (non-NVIDIA vendors), and special values ("all", "none", "void") are
// intentionally ignored so validation only flags unambiguous full-GPU mismatches.
func parseCheckpointNvidiaDevices(envs map[string]string) []string {
	raw := strings.TrimSpace(envs[constants.NvidiaVisibleAllDeviceEnv])
	if raw == "" {
		return nil
	}
	var devices []string
	for token := range strings.SplitSeq(raw, ",") {
		token = strings.TrimSpace(token)
		if len(token) <= 4 || !strings.EqualFold(token[:4], "GPU-") {
			continue
		}
		devices = append(devices, "GPU-"+token[4:])
	}
	return devices
}
