package utils

import (
	context "context"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const MaxGPUCounterPerAllocation = 128

// IsGPUMissing returns true when the GPU device was marked missing by hypervisor
// discovery (physical device not enumerated on the node while workloads still
// reference it). Missing GPUs must be excluded from scheduling, phase sync and
// capacity statistics until they either recover or are deleted by a later
// discovery run once idle.
func IsGPUMissing(gpu *tfv1.GPU) bool {
	return gpu.Annotations[constants.GPUMissingSinceAnnotationKey] != ""
}

func GPUResourcesFromAnnotations(annotations map[string]string) (*tfv1.Resources, error) {
	if annotations[constants.IsolationModeAnnotation] == tfv1.IsolationModeShared {
		if _, exists := annotations[constants.SharedLegacyResourcesAnnotation]; exists {
			var err error
			annotations, err = sharedOriginalResourceAnnotations(annotations)
			if err != nil {
				return nil, err
			}
		}
	}
	result := tfv1.Resources{}
	resInfo := []struct {
		key string
		dst *resource.Quantity
	}{
		{constants.TFLOPSRequestAnnotation, &result.Requests.Tflops},
		{constants.TFLOPSLimitAnnotation, &result.Limits.Tflops},
		{constants.VRAMRequestAnnotation, &result.Requests.Vram},
		{constants.VRAMLimitAnnotation, &result.Limits.Vram},
	}
	for _, info := range resInfo {
		annotation, ok := annotations[info.key]
		if !ok {
			// Should not happen
			return nil, fmt.Errorf("missing gpu resource annotation %q", info.key)
		}
		q, err := resource.ParseQuantity(annotation)
		if err != nil {
			return nil, fmt.Errorf("failed to parse %q: %v", info.key, err)
		}
		*info.dst = q
	}

	return &result, nil
}

func GPUResourcesToAnnotations(resources *tfv1.Resources) map[string]string {
	return map[string]string{
		constants.TFLOPSRequestAnnotation: resources.Requests.Tflops.String(),
		constants.TFLOPSLimitAnnotation:   resources.Limits.Tflops.String(),
		constants.VRAMRequestAnnotation:   resources.Requests.Vram.String(),
		constants.VRAMLimitAnnotation:     resources.Limits.Vram.String(),
	}
}

func ComputePercentToTflops(gpuCapacity resource.Quantity, gpuResRequest tfv1.Resource) *resource.Quantity {
	requiredTflops := gpuResRequest.ComputePercent.AsApproximateFloat64() * gpuCapacity.AsApproximateFloat64() / 100
	return resource.NewQuantity(int64(requiredTflops), resource.DecimalSI)
}

// TflopsToComputePercent is the single conversion of a compute quantity given in
// TFLOPS into the share (1-100, in percent) of a device with the given TFLOPS
// capacity. The scheduler and the hypervisor both use it, for every isolation
// mode, so a limit never maps to two different percentages.
//
// Both arguments are in TensorFusion TFLOPS, i.e. the unit of the GPU
// resource's status.capacity.tflops. The result is rounded up to the next whole
// percent, so a non-zero limit never becomes zero and the granted share always
// covers the limit, and it is capped at 100. A ratio that is a whole number up
// to floating-point noise (7 of 25 TFLOPS is 28.000000000000004) is not pushed
// to the next percent.
//
// It returns false when there is nothing to convert: a non-positive or
// non-finite limit, or an unknown (non-positive or non-finite) capacity.
func TflopsToComputePercent(tflops, capacityTflops float64) (uint32, bool) {
	for _, value := range []float64{tflops, capacityTflops} {
		if math.IsNaN(value) || math.IsInf(value, 0) || value <= 0 {
			return 0, false
		}
	}
	const roundingNoise = 1e-9
	percent := math.Ceil(tflops*100/capacityTflops - roundingNoise)
	if percent < 1 {
		return 1, true
	}
	if percent > 100 {
		return 100, true
	}
	return uint32(percent), true
}

// GetActualTflops returns the actual TFLOPs value from a Resource.
// If ComputePercent is set, it converts it to TFLOPs using the provided GPU capacity.
// Otherwise, it returns the Tflops value directly.
// Returns nil if both Tflops and ComputePercent are zero or if ComputePercent is set but gpuCapacity is zero.
func GetActualTflops(gpuCapacity resource.Quantity, res tfv1.Resource) *resource.Quantity {
	if !res.ComputePercent.IsZero() {
		if gpuCapacity.IsZero() {
			return nil
		}
		return ComputePercentToTflops(gpuCapacity, res)
	}
	if res.Tflops.IsZero() {
		return nil
	}
	result := res.Tflops.DeepCopy()
	return &result
}

// GetActualTflopsFloat64 returns the actual TFLOPs value as float64 from a Resource.
// Similar to GetActualTflops but returns float64 for precision-sensitive use cases like metrics.
// Returns 0 if both Tflops and ComputePercent are zero, or if ComputePercent is set but gpuCapacity is zero.
func GetActualTflopsFloat64(gpuCapacity resource.Quantity, res tfv1.Resource) float64 {
	if !res.ComputePercent.IsZero() {
		if gpuCapacity.IsZero() {
			return 0
		}
		return res.ComputePercent.AsApproximateFloat64() * gpuCapacity.AsApproximateFloat64() / 100
	}
	return res.Tflops.AsApproximateFloat64()
}

// ParseIndicesAnnotation parses a comma-separated GPU index annotation
// (e.g. "0,2,3"). Returns (indices, hasError). Previously the error path
// silently coerced any unparseable token to 0, which caused garbage input
// like "abc,xyz" to be accepted as "[0, 0]" and then passed straight to
// the GPUIndexFilter as if the user had asked for GPU 0. Reject the whole
// annotation on any malformed / negative / out-of-range token instead.
func ParseIndicesAnnotation(gpuIndicesStr string) ([]int32, bool) {
	if gpuIndicesStr == "" {
		return nil, false
	}
	parts := strings.Split(gpuIndicesStr, ",")
	gpuIndices := make([]int32, 0, len(parts))
	for _, raw := range parts {
		token := strings.TrimSpace(raw)
		indexInt, err := strconv.Atoi(token)
		if err != nil {
			ctrl.Log.Error(err, "Invalid GPU index annotation", "index", token)
			return nil, true
		}
		if indexInt < 0 || indexInt > math.MaxInt32 {
			ctrl.Log.Error(fmt.Errorf("out of range"),
				"Invalid GPU index range, must be 0..MaxInt32",
				"index", indexInt)
			return nil, true
		}
		gpuIndices = append(gpuIndices, int32(indexInt))
	}
	return gpuIndices, false
}

func ComposeAllocationRequest(ctx context.Context, pod *corev1.Pod) (*tfv1.AllocRequest, string, error) {
	// allow Pods with no requests/limits to use TensorFusion, Pod webhook will ensure at least one request/limit is set
	gpuRequestResource, err := GetGPUResource(pod, true)
	if err != nil {
		log.FromContext(ctx).Error(err, "Invalid gpu request annotation", "pod", pod.Name, "namespace", pod.Namespace)
	}
	gpuLimitResource, err := GetGPUResource(pod, false)
	if err != nil {
		log.FromContext(ctx).Error(err, "Invalid gpu limit annotation", "pod", pod.Name, "namespace", pod.Namespace)
	}

	count := 1
	if gpuCountStr, exists := pod.Annotations[constants.GpuCountAnnotation]; exists {
		count, err = strconv.Atoi(gpuCountStr)
		if err != nil {
			return &tfv1.AllocRequest{}, "invalid gpu count annotation", err
		}
		if count < 1 || count > 128 {
			return &tfv1.AllocRequest{}, "invalid gpu count annotation",
				fmt.Errorf("gpu count %d out of range [1, 128]", count)
		}
	}
	if count > MaxGPUCounterPerAllocation {
		return &tfv1.AllocRequest{}, "gpu count annotation is too large", nil
	}

	qosLevel := tfv1.QoSLevel(pod.Annotations[constants.QoSLevelAnnotation])
	if qosLevel == "" {
		qosLevel = tfv1.QoSMedium
	}

	gpuVendor := pod.Annotations[constants.GpuVendorAnnotation]

	gpuIndices, hasError := ParseIndicesAnnotation(pod.Annotations[constants.GpuIndicesAnnotation])
	if hasError {
		return &tfv1.AllocRequest{}, "invalid gpu-indices annotation",
			fmt.Errorf("can not parse gpu indices annotation")
	}

	// Read isolation mode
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

	// Read partition template ID annotation if in partitioned mode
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

func ParsePodIndexResourceClaim(pod *corev1.Pod) (int, error) {
	var legacyIndex int64
	var hasLegacyIndex bool
	for _, containers := range [][]corev1.Container{pod.Spec.Containers, pod.Spec.InitContainers} {
		for _, container := range containers {
			for indexKey, indexValue := range container.Resources.Limits {
				key := string(indexKey)
				if key == constants.PodIndexAnnotation {
					legacyIndex = indexValue.Value()
					hasLegacyIndex = true
					continue
				}
				if strings.HasPrefix(key, constants.PodIndexAnnotation+constants.PodIndexDelimiter) {
					indexStr := strings.TrimPrefix(key, constants.PodIndexAnnotation+constants.PodIndexDelimiter)
					indexInt, err := strconv.ParseInt(indexStr, 16, 64)
					if err != nil {
						return 0, fmt.Errorf("failed to parse tensor fusion index of Pod resource limits: %v", err)
					}
					if indexInt < 0 || indexInt >= constants.IndexKeyLength {
						return 0, fmt.Errorf("tensor fusion index of Pod resource limits out of range: %d", indexInt)
					}
					return int(indexValue.Value()) + int(indexInt)*constants.IndexModLength, nil
				}
			}
		}
	}
	if hasLegacyIndex {
		if legacyIndex < 1 || legacyIndex > constants.LegacyIndexDeviceCount {
			return 0, fmt.Errorf("legacy tensor fusion index of Pod resource limits out of range: %d", legacyIndex)
		}
		return int(legacyIndex), nil
	}
	return 0, fmt.Errorf("tensor fusion index of Pod resource limits is missing in any container")
}
