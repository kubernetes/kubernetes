/*
Copyright 2024 The Kubernetes Authors.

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

package state

import (
	"slices"
	"time"

	resourceapi "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
)

type ClaimInfoStateList []ClaimInfoState

// +k8s:deepcopy-gen=true
type ClaimInfoState struct {
	// ClaimUID is the UID of a resource claim
	ClaimUID types.UID

	// ClaimName is the name of a resource claim
	ClaimName string

	// Namespace is a claim namespace
	Namespace string

	// PodUIDs is a set of pod UIDs that reference a resource
	PodUIDs sets.Set[string]

	// AllocationTimestamp is the AllocationResult.AllocationTimestamp of the
	// claim when this entry was created. It is nil in checkpoints written by
	// older kubelets and for claims allocated without a timestamp. In those
	// cases the entry is matched by UID only and the timestamp gets replaced.
	//
	// The intent is to detect the following situation:
	// - Claim gets prepared.
	// - Pod is force-deleted and the same claim gets allocated again for a second pod.
	// - Second pod skips NodePrepareResources because the claim is still considered prepared.
	//
	// This does not provide a 100% fool-proof protection because the timestamp
	// has only second resolution and is not always set.
	AllocationTimestamp *metav1.Time `json:",omitempty"`

	// DriverState contains information about all drivers which have allocation
	// results in the claim, even if they don't provide devices for their results.
	DriverState map[string]DriverState
}

// DriverState is used to store per-device claim info state in a checkpoint
// +k8s:deepcopy-gen=true
type DriverState struct {
	Devices []Device
	// SkipNodeOperations allows kubelet to bypass node-local gRPC calls (NodePrepareResources
	// and/or NodeUnprepareResources) when allocated devices do not require them.
	SkipNodeOperations []resourceapi.SkipNodeOperation `json:"skipNodeOperations,omitempty"`
}

// Skips checks whether the given operation or wildcard '*' is present in SkipNodeOperations.
func (s DriverState) Skips(op resourceapi.SkipNodeOperation) bool {
	return slices.Contains(s.SkipNodeOperations, resourceapi.SkipNodeOperationAll) ||
		slices.Contains(s.SkipNodeOperations, op)
}

// Device is how a DRA driver described an allocated device in a claim
// to kubelet. RequestName, ShareID, and CDI device IDs are optional.
// +k8s:deepcopy-gen=true
type Device struct {
	PoolName     string
	DeviceName   string
	ShareID      *types.UID
	RequestNames []string
	CDIDeviceIDs []string
}

// DevicesHealthMap is a map between driver names and the list of the device's health.
type DevicesHealthMap map[string]DriverHealthState

// DriverHealthState is used to store health information of all devices of a driver.
type DriverHealthState struct {
	// Devices maps a device's unique key ("<pool>/<device>") to its health state.
	Devices map[string]DeviceHealth
}

type DeviceHealthStatus string

const (
	// DeviceHealthStatusHealthy represents a healthy device.
	DeviceHealthStatusHealthy DeviceHealthStatus = "Healthy"
	// DeviceHealthStatusUnhealthy represents an unhealthy device.
	DeviceHealthStatusUnhealthy DeviceHealthStatus = "Unhealthy"
	// DeviceHealthStatusUnknown represents a device with unknown health status.
	DeviceHealthStatusUnknown DeviceHealthStatus = "Unknown"
)

// DeviceHealth is used to store health information of a device.
type DeviceHealth struct {
	// PoolName is the name of the pool where the device is allocated.
	PoolName string

	// DeviceName is the name of the device.
	// The full identifier is '<driver name>/<pool name>/<device name>' across the system.
	DeviceName string

	// Health is the health status of the device.
	// Statuses: "Healthy", "Unhealthy", "Unknown".
	Health DeviceHealthStatus

	// LastUpdated keeps track of the last health status update of this device.
	LastUpdated time.Time

	// HealthCheckTimeout is the timeout for the health check of the device.
	// Zero value means use the default timeout (DefaultHealthTimeout).
	// This ensures backward compatibility with existing data.
	HealthCheckTimeout time.Duration

	// Message provides additional details about the device's health status.
	// This field is optional and may be empty.
	Message string
}
