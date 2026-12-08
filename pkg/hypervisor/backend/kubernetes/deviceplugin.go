/*
Copyright 2024.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package kubernetes

import (
	"context"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/NexusGPU/tensor-fusion/pkg/hypervisor/api"
	"github.com/NexusGPU/tensor-fusion/pkg/hypervisor/framework"
	"github.com/samber/lo"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/klog/v2"
	pluginapi "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
)

const (
	// DevicePluginPath is the path where device plugins should register
	DevicePluginPath = "/var/lib/kubelet/device-plugins"
	// KubeletSocket is the kubelet registration socket
	KubeletSocket = "kubelet.sock"
	// DevicePluginEndpoint is the endpoint name for this device plugin
	DevicePluginEndpoint = "tensor-fusion-index-%d.sock"
	// LegacyDevicePluginEndpoint reuses the v1 endpoint so kubelet replaces the
	// old registration cleanly while a node is running the v2 hypervisor.
	LegacyDevicePluginEndpoint = "tensor-fusion.sock"
)

// DevicePlugin implements the Kubernetes device plugin interface
type DevicePlugin struct {
	pluginapi.UnimplementedDevicePluginServer

	ctx              context.Context
	deviceController framework.DeviceController
	allocateWorker   func(context.Context, *api.WorkerInfo) (*api.WorkerAllocation, error)
	kubeletClient    *PodCacheManager
	checkpointPath   string
	// allocatedContainerDevices replaces the per-pod kubelet pod-resources query in tests.
	allocatedContainerDevices func(ctx context.Context, namespace, name string) (map[string][]string, error)
	// allocatedPodDevices replaces the node-wide kubelet pod-resources query in tests.
	allocatedPodDevices func(ctx context.Context) (map[types.NamespacedName]map[string][]string, error)

	podResourcesMu   sync.Mutex
	podResourcesConn *grpc.ClientConn

	servedMu      sync.Mutex
	servedDevices map[string][][]string // workerUID -> distinct sorted DevicesIds sets already returned by Allocate

	server            *grpc.Server
	socketPath        string
	resourceNameIndex int
	resourceName      string
	deviceCount       int
}

// NewDevicePlugins creates a new device plugin instance
func NewDevicePlugins(
	ctx context.Context,
	deviceController framework.DeviceController,
	allocateWorker func(context.Context, *api.WorkerInfo) (*api.WorkerAllocation, error),
	kubeletClient *PodCacheManager,
) []*DevicePlugin {
	devicePlugins := make([]*DevicePlugin, 0, constants.IndexKeyLength+1)
	devicePlugins = append(devicePlugins, &DevicePlugin{
		ctx:               ctx,
		deviceController:  deviceController,
		allocateWorker:    allocateWorker,
		kubeletClient:     kubeletClient,
		socketPath:        filepath.Join(DevicePluginPath, LegacyDevicePluginEndpoint),
		resourceNameIndex: -1,
		resourceName:      constants.PodIndexAnnotation,
		deviceCount:       constants.LegacyIndexDeviceCount,
	})
	for i := range constants.IndexKeyLength {
		devicePlugins = append(devicePlugins, &DevicePlugin{
			ctx:               ctx,
			deviceController:  deviceController,
			allocateWorker:    allocateWorker,
			kubeletClient:     kubeletClient,
			socketPath:        filepath.Join(DevicePluginPath, fmt.Sprintf(DevicePluginEndpoint, i)),
			resourceNameIndex: i,
			resourceName:      fmt.Sprintf("%s%s%x", constants.PodIndexAnnotation, constants.PodIndexDelimiter, i),
			deviceCount:       constants.IndexModLength * (constants.IndexModLength + 1) / 2,
		})
	}
	return devicePlugins
}

// Start starts the device plugin gRPC server and registers with kubelet
func (dp *DevicePlugin) Start() error {
	// Clean up any existing socket
	// Check if file exists first to avoid permission errors on non-existent files
	if _, err := os.Stat(dp.socketPath); err == nil {
		// File exists, try to remove it
		if err := os.Remove(dp.socketPath); err != nil {
			return fmt.Errorf("failed to remove existing socket: %w", err)
		}
	} else if !os.IsNotExist(err) {
		// Some other error checking file existence (e.g., permission denied on parent directory)
		// Log warning but continue - net.Listen will handle it
		klog.Warningf("Could not check socket file existence: %v", err)
	}

	// Create directory if it doesn't exist
	if err := os.MkdirAll(DevicePluginPath, 0750); err != nil {
		return fmt.Errorf("failed to create device plugin directory: %w", err)
	}

	// Create Unix socket listener
	listener, err := net.Listen("unix", dp.socketPath)
	if err != nil {
		return fmt.Errorf("failed to create listener: %w", err)
	}

	// Create gRPC server
	dp.server = grpc.NewServer()
	pluginapi.RegisterDevicePluginServer(dp.server, dp)

	// Start gRPC server
	go func() {
		klog.V(4).Infof("Starting device plugin gRPC server on %s", dp.socketPath)
		if err := dp.server.Serve(listener); err != nil {
			klog.Errorf("Device plugin gRPC server error: %v", err)
		}
	}()

	// Wait for server to be ready
	conn, err := dp.dial(dp.socketPath, 3*time.Second)
	if err != nil {
		return fmt.Errorf("failed to dial device plugin socket: %w", err)
	}
	_ = conn.Close()

	// Register with kubelet
	if err := dp.register(); err != nil {
		return fmt.Errorf("failed to register with kubelet: %w", err)
	}
	return nil
}

// Stop stops the device plugin
func (dp *DevicePlugin) Stop() error {
	dp.podResourcesMu.Lock()
	if dp.podResourcesConn != nil {
		_ = dp.podResourcesConn.Close()
		dp.podResourcesConn = nil
	}
	dp.podResourcesMu.Unlock()
	if dp.server != nil {
		dp.server.Stop()
	}
	return os.Remove(dp.socketPath)
}

// register registers the device plugin with kubelet
func (dp *DevicePlugin) register() error {
	kubeletSocketPath := filepath.Join(DevicePluginPath, KubeletSocket)

	// Check if kubelet socket exists
	if _, err := os.Stat(kubeletSocketPath); os.IsNotExist(err) {
		return fmt.Errorf(
			"kubelet socket does not exist at %s (kubelet may not be running or device plugin support not enabled)",
			kubeletSocketPath,
		)
	} else if err != nil {
		return fmt.Errorf("failed to check kubelet socket: %w", err)
	}

	conn, err := dp.dial(kubeletSocketPath, 5*time.Second)
	if err != nil {
		return fmt.Errorf("failed to dial kubelet: %w", err)
	}
	defer func() {
		_ = conn.Close()
	}()

	client := pluginapi.NewRegistrationClient(conn)
	req := &pluginapi.RegisterRequest{
		Version:      pluginapi.Version,
		Endpoint:     filepath.Base(dp.socketPath),
		ResourceName: dp.resourceName,
		Options: &pluginapi.DevicePluginOptions{
			PreStartRequired:                false,
			GetPreferredAllocationAvailable: false,
		},
	}

	_, err = client.Register(context.Background(), req)
	if err != nil {
		return fmt.Errorf("failed to register: %w", err)
	}

	klog.V(4).Infof("Successfully registered device plugin with kubelet: %s", dp.resourceName)
	return nil
}

// dial establishes a connection to a Unix socket
func (dp *DevicePlugin) dial(unixSocketPath string, timeout time.Duration) (*grpc.ClientConn, error) {
	// Use unix:// prefix for gRPC to recognize it as a Unix socket
	// The dialer will receive the full address, so we need to strip the prefix
	target := "unix://" + unixSocketPath
	conn, err := grpc.NewClient(target,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithContextDialer(func(ctx context.Context, addr string) (net.Conn, error) {
			// Strip unix:// prefix to get the actual socket path
			socketPath := addr
			if len(addr) > 7 && addr[:7] == "unix://" {
				socketPath = addr[7:]
			}
			return net.DialTimeout("unix", socketPath, timeout)
		}),
	)
	return conn, err
}

// GetDevicePluginOptions returns options for the device plugin
func (dp *DevicePlugin) GetDevicePluginOptions(
	ctx context.Context,
	req *pluginapi.Empty,
) (*pluginapi.DevicePluginOptions, error) {
	return &pluginapi.DevicePluginOptions{
		PreStartRequired:                false,
		GetPreferredAllocationAvailable: false,
	}, nil
}

// ListAndWatch streams device list and health updates
func (dp *DevicePlugin) ListAndWatch(req *pluginapi.Empty, stream pluginapi.DevicePlugin_ListAndWatchServer) error {
	klog.V(4).Infof("ListAndWatch called for device plugin resource %s", dp.resourceName)

	// Build initial device list
	devices := make([]*pluginapi.Device, dp.deviceCount)
	for i := range dp.deviceCount {
		devices[i] = &pluginapi.Device{
			ID:     dp.deviceID(i),
			Health: pluginapi.Healthy,
		}
	}

	// Send initial device list
	if err := stream.Send(&pluginapi.ListAndWatchResponse{Devices: devices}); err != nil {
		return fmt.Errorf("failed to send initial device list: %w", err)
	}

	// Keep the stream alive by blocking until context is cancelled or connection is closed
	// This is required by Kubernetes device plugin API - the stream must remain open
	// to allow kubelet to receive device health updates
	<-stream.Context().Done()

	// Check if context was cancelled due to error or normal shutdown
	if err := stream.Context().Err(); err != nil {
		klog.Infof("ListAndWatch stream ended for device plugin resource %s: %v", dp.resourceName, err)
		return err
	}

	klog.Infof("ListAndWatch stream closed normally for device plugin resource %s", dp.resourceName)
	return nil
}

func (dp *DevicePlugin) deviceID(index int) string {
	if dp.resourceNameIndex < 0 {
		// Keep v1's IDs stable so kubelet can reuse its device-plugin
		// checkpoint while the hypervisor is replaced.
		return fmt.Sprintf("%d", index)
	}
	return fmt.Sprintf("%d-%d", dp.resourceNameIndex, index+1)
}

// Allocate handles device allocation requests from kubelet
func (dp *DevicePlugin) Allocate(
	ctx context.Context,
	req *pluginapi.AllocateRequest,
) (*pluginapi.AllocateResponse, error) {
	if dp.allocateWorker == nil {
		return nil, fmt.Errorf("worker initialization is not configured")
	}
	responses := make([]*pluginapi.ContainerAllocateResponse, 0, len(req.ContainerRequests))
	klog.Infof(
		"Allocate called for device plugin resource %s, container requests: %d",
		dp.resourceName,
		len(req.ContainerRequests),
	)

	for containerIdx, containerReq := range req.ContainerRequests {
		podIndex := len(containerReq.DevicesIds)
		maxPodIndex := constants.IndexModLength
		if dp.resourceNameIndex < 0 {
			maxPodIndex = constants.LegacyIndexDeviceCount
		}
		if podIndex <= 0 || podIndex > maxPodIndex {
			return nil, fmt.Errorf(
				"container request %d dummy device requests is not valid: (expected index value 1-%d)",
				containerIdx,
				maxPodIndex,
			)
		}

		podIndexFull := podIndex
		if dp.resourceNameIndex >= 0 {
			podIndexFull += dp.resourceNameIndex * constants.IndexModLength
		}

		klog.V(4).Infof(
			"Processing allocation for container index %d, pod index %d (from DevicesIds)",
			containerIdx,
			podIndexFull,
		)
		// Resolve the unique unallocated worker Pod claiming this resource and
		// index, excluding Pods whose claiming containers kubelet already
		// allocated under different DevicesIds.
		workerInfo, err := dp.resolveWorkerForAllocation(ctx, podIndexFull, containerReq.DevicesIds)
		if err != nil {
			klog.Errorf("Failed to get worker info for pod index %d: %v", podIndexFull, err)
			return nil, fmt.Errorf("failed to get worker info for pod index %d: %w", podIndexFull, err)
		}
		if workerInfo == nil {
			return nil, fmt.Errorf("worker info not found for pod index %d", podIndexFull)
		}
		// Call allocation controller to allocate
		allocResp, err := dp.allocateWorker(ctx, workerInfo)
		if err != nil {
			return nil, fmt.Errorf(
				"failed to allocate devices for worker %s %s: %w",
				workerInfo.WorkerName,
				workerInfo.WorkerUID,
				err,
			)
		}

		envs, devices, err := dp.containerExposure(ctx, allocResp, containerReq.DevicesIds)
		if err != nil {
			klog.Errorf("Failed to resolve devices of a container of worker %s: %v", workerInfo.WorkerUID, err)
			return nil, err
		}

		dp.recordServedAllocation(workerInfo.WorkerUID, containerReq.DevicesIds)

		containerResp := &pluginapi.ContainerAllocateResponse{
			Envs: envs,
			Mounts: lo.Map(allocResp.Mounts, func(mount *api.Mount, _ int) *pluginapi.Mount {
				return &pluginapi.Mount{
					ContainerPath: mount.GuestPath,
					HostPath:      mount.HostPath,
				}
			}),
			Devices: lo.Map(devices, func(device *api.DeviceSpec, _ int) *pluginapi.DeviceSpec {
				return &pluginapi.DeviceSpec{
					ContainerPath: device.GuestPath,
					HostPath:      device.HostPath,
					Permissions:   device.Permissions,
				}
			}),
			// CdiDevices is intentionally empty: nvidia-container-toolkit reads
			// NVIDIA_VISIBLE_DEVICES from Envs and handles injection uniformly
			// in both legacy and CDI-enabled runtime modes. Populating this
			// list would force containerd >=1.7 into strict CDI lookup that
			// fails on nodes without a CDI spec. The dummy index resource is
			// also not a real CDI device, so it must not be echoed here.
			CdiDevices: []*pluginapi.CDIDevice{},
		}

		// For partitioned mode, store MIG instance UUIDs in pod annotation
		// so allocation state can be recovered after hypervisor restart.
		if partitionUUIDs := buildPartitionUUIDsAnnotation(allocResp.DeviceInfos); partitionUUIDs != "" {
			containerResp.Annotations = map[string]string{
				constants.PartitionUUIDsAnnotation: partitionUUIDs,
			}
		}
		responses = append(responses, containerResp)
	}

	return &pluginapi.AllocateResponse{
		ContainerResponses: responses,
	}, nil
}

// PreStartContainer is called before container start (optional)
func (dp *DevicePlugin) PreStartContainer(
	ctx context.Context,
	req *pluginapi.PreStartContainerRequest,
) (*pluginapi.PreStartContainerResponse, error) {
	return &pluginapi.PreStartContainerResponse{}, nil
}

// GetPreferredAllocation returns preferred device allocation (optional)
func (dp *DevicePlugin) GetPreferredAllocation(
	ctx context.Context,
	req *pluginapi.PreferredAllocationRequest,
) (*pluginapi.PreferredAllocationResponse, error) {
	return &pluginapi.PreferredAllocationResponse{
		ContainerResponses: []*pluginapi.ContainerPreferredAllocationResponse{},
	}, nil
}

// buildPartitionUUIDsAnnotation builds a comma-separated string of "partitionUUID:parentGPU" pairs
// from the allocation's DeviceInfos. Returns empty string if no partitioned devices.
func buildPartitionUUIDsAnnotation(deviceInfos []*api.DeviceInfo) string {
	var pairs []string
	for _, d := range deviceInfos {
		if d.ParentUUID != "" {
			pairs = append(pairs, d.UUID+":"+d.ParentUUID)
		}
	}
	return strings.Join(pairs, ",")
}
