/*
Copyright The Kubernetes Authors.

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

package kubeletplugin

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	cdispec "tags.cncf.io/container-device-interface/specs-go"

	resourceapi "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	runtimeserializer "k8s.io/apimachinery/pkg/runtime/serializer"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/dynamic-resource-allocation/api/metadata"
	"k8s.io/dynamic-resource-allocation/api/metadata/install"
	"k8s.io/dynamic-resource-allocation/devicemetadata"
	"k8s.io/dynamic-resource-allocation/resourceclaim"
)

// metadataScheme has both internal and versioned metadata types registered.
// metadataCodecFactory provides serializers and deserializers derived from
// the scheme. Per-version encoders are created in newMetadataWriter so
// that each writer can target exactly the versions it was configured for.
var (
	metadataScheme       = install.NewScheme()
	metadataCodecFactory = runtimeserializer.NewCodecFactory(metadataScheme)
	metadataSerializer   runtime.Serializer
)

func init() {
	info, ok := runtime.SerializerInfoForMediaType(metadataCodecFactory.SupportedMediaTypes(), runtime.ContentTypeJSON)
	if !ok {
		panic("no JSON serializer registered for metadata scheme")
	}
	metadataSerializer = info.PrettySerializer
}

// decodeFirstMetadata reads a metadata stream and decodes the first
// compatible object into the internal DeviceMetadata type.
func decodeFirstMetadata(data []byte) (*metadata.DeviceMetadata, error) {
	var dm metadata.DeviceMetadata
	if err := devicemetadata.DecodeMetadataFromStream(json.NewDecoder(bytes.NewReader(data)), &dm); err != nil {
		return nil, err
	}
	return &dm, nil
}

const (
	// metadataSubDir is the subdirectory under the plugin data directory
	// where metadata files are stored on the host.
	metadataSubDir = "dra-device-metadata"

	// DefaultCDIDir is the default directory for CDI spec files.
	DefaultCDIDir = "/var/run/cdi"

	metadataFilePerms = os.FileMode(0644)
	metadataDirPerms  = os.FileMode(0755)
)

// claimRef bundles the identity and pod-level reference for a ResourceClaim.
// It is threaded through the write path so individual functions don't need
// long parameter lists.
type claimRef struct {
	namespace    string
	name         string
	uid          types.UID
	podClaimName *string
}

func newClaimRef(claim *resourceapi.ResourceClaim) claimRef {
	ref := claimRef{
		namespace: claim.Namespace,
		name:      claim.Name,
		uid:       claim.UID,
	}
	if v, ok := claim.Annotations[resourceapi.PodResourceClaimAnnotation]; ok {
		ref.podClaimName = &v
	}
	return ref
}

// metadataWriter handles writing metadata files and CDI specs for the
// device metadata feature. See k8s.io/dynamic-resource-allocation/api/metadata
// for the file format and container path layout.
type metadataWriter struct {
	driverName    string
	pluginDataDir string
	cdiDir        string
	versions      []schema.GroupVersion
	encoders      map[schema.GroupVersion]runtime.Encoder
	fileOps       MetadataFileOperations
}

// newMetadataWriter creates a new metadataWriter that writes metadata files
// for each of the specified API versions. Unsupported versions are silently
// skipped, but an error is returned if none of the requested versions are
// supported by the metadata scheme.
func newMetadataWriter(driverName, pluginDataDir, cdiDir string, versions []schema.GroupVersion, fileOps MetadataFileOperations) (*metadataWriter, error) {
	var supported []schema.GroupVersion
	encoders := make(map[schema.GroupVersion]runtime.Encoder, len(versions))
	for _, gv := range versions {
		if !metadataScheme.IsVersionRegistered(gv) {
			continue
		}
		supported = append(supported, gv)
		encoders[gv] = metadataCodecFactory.EncoderForVersion(metadataSerializer, gv)
	}
	if len(supported) == 0 {
		// TODO(KEP#5304): Currently there are no defaults, drivers should explicitly use use `MetadataVersions`
		// options to supply a version
		return nil, fmt.Errorf("none of the requested metadata API versions %v are supported", versions)
	}
	return &metadataWriter{
		driverName:    driverName,
		pluginDataDir: pluginDataDir,
		cdiDir:        cdiDir,
		versions:      supported,
		encoders:      encoders,
		fileOps:       fileOps,
	}, nil
}

// preparedRequestDevices holds devices grouped under a single base request
// along with the canonical request reference (which may include a subrequest
// suffix) to record inside the metadata file.
type preparedRequestDevices struct {
	requestRef string
	devices    []Device
}

// claimRequestRefs returns a map from base request name to canonical request
// reference for all requests in claim belonging to driverName, along with
// whether the references come from claim.Status.Allocation.
func claimRequestRefs(claim *resourceapi.ResourceClaim, driverName string) (map[string]string, bool) {
	refs := make(map[string]string)
	if claim.Status.Allocation != nil {
		for _, res := range claim.Status.Allocation.Devices.Results {
			if res.Driver != driverName {
				continue
			}
			refs[resourceclaim.BaseRequestRef(res.Request)] = res.Request
		}
		return refs, true
	}
	for _, req := range claim.Spec.Devices.Requests {
		refs[req.Name] = req.Name
	}
	return refs, false
}

// groupPreparedDevicesByRequest groups prepared devices by base request name.
// Devices with an empty Requests list are associated with all requests for
// driverName in the claim; devices mixing base and subrequest names for the
// same request are merged into a single group.
func groupPreparedDevicesByRequest(
	claim *resourceapi.ResourceClaim,
	driverName string,
	devices []Device,
) map[string]*preparedRequestDevices {
	claimReqs, hasAllocation := claimRequestRefs(claim, driverName)
	groups := make(map[string]*preparedRequestDevices)

	ensureGroup := func(baseReq, reqRef string) *preparedRequestDevices {
		g, ok := groups[baseReq]
		if !ok {
			canonicalRef := reqRef
			if hasAllocation {
				if allocatedRef, hasAlloc := claimReqs[baseReq]; hasAlloc {
					canonicalRef = allocatedRef
				}
			}
			g = &preparedRequestDevices{requestRef: canonicalRef}
			groups[baseReq] = g
			return g
		}
		// When allocation results are absent (e.g., synthetic unit tests),
		// prefer the more specific subrequest reference over the base name.
		if _, hasAlloc := claimReqs[baseReq]; (!hasAllocation || !hasAlloc) && resourceclaim.IsSubRequestRef(reqRef) {
			g.requestRef = reqRef
		}
		return g
	}

	for _, dev := range devices {
		if len(dev.Requests) == 0 {
			for baseReq, reqRef := range claimReqs {
				g := ensureGroup(baseReq, reqRef)
				g.devices = append(g.devices, dev)
			}
			continue
		}
		seen := make(map[string]bool, len(dev.Requests))
		for _, reqRef := range dev.Requests {
			baseReq := resourceclaim.BaseRequestRef(reqRef)
			g := ensureGroup(baseReq, reqRef)
			if !seen[baseReq] {
				seen[baseReq] = true
				g.devices = append(g.devices, dev)
			}
		}
	}

	return groups
}

// processPreparedClaim writes metadata files and CDI specs for all requests
// in the prepared claim. It returns a map of base request name to CDI device
// ID that the caller should inject into the gRPC response.
func (w *metadataWriter) processPreparedClaim(
	claim *resourceapi.ResourceClaim,
	devices []Device,
) (map[string]string, error) {
	ref := newClaimRef(claim)
	groups := groupPreparedDevicesByRequest(claim, w.driverName, devices)
	cdiDeviceIDs := make(map[string]string, len(groups))

	for baseReq, group := range groups {
		if err := w.writeMetadataFile(ref, baseReq, group.requestRef, group.devices); err != nil {
			return nil, fmt.Errorf("write metadata for request %q: %w", group.requestRef, err)
		}

		cdiID, err := w.writeCDISpec(ref, claim, baseReq)
		if err != nil {
			return nil, fmt.Errorf("write CDI spec for request %q: %w", group.requestRef, err)
		}

		cdiDeviceIDs[baseReq] = cdiID
	}

	return cdiDeviceIDs, nil
}

// cleanupClaim removes all metadata files and CDI specs for a claim.
// It is a no-op if no files exist for the given claim.
func (w *metadataWriter) cleanupClaim(claimNamespace, claimName string, claimUID types.UID) error {
	metadataDir := w.claimMetadataDir(claimNamespace, claimName)
	if err := w.fileOps.RemoveAll(metadataDir); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("remove metadata directory %s: %w", metadataDir, err)
	}

	pattern := filepath.Join(w.cdiDir, fmt.Sprintf("%s_metadata_%s_*.json", w.driverName, string(claimUID)))
	matches, err := w.fileOps.Glob(pattern)
	if err != nil {
		return fmt.Errorf("glob CDI specs %s: %w", pattern, err)
	}
	for _, cdiPath := range matches {
		if err := w.fileOps.Remove(cdiPath); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("remove CDI spec %s: %w", cdiPath, err)
		}
	}

	return nil
}

// updateRequestMetadata overwrites the metadata file for a specific request.
// It reads the existing stream to obtain the current generation, increments
// it, and writes back the updated metadata as a new stream. This is used by
// drivers during NRI hooks when device details (e.g., network info) become
// available after PrepareResourceClaims.
//
// requestName may include a subrequest name (e.g. "gpu/high-memory"); the
// base request name is used for the file path.
func (w *metadataWriter) updateRequestMetadata(
	ref claimRef,
	requestName string,
	devices []Device,
) error {
	baseReq := resourceclaim.BaseRequestRef(requestName)
	filePath := w.metadataFilePath(ref.namespace, ref.name, baseReq)

	existing, err := w.fileOps.ReadFile(filePath)
	if err != nil {
		if os.IsNotExist(err) {
			return fmt.Errorf("request %q not found in prepared claim %s/%s", requestName, ref.namespace, ref.name)
		}
		return fmt.Errorf("read metadata file: %w", err)
	}

	prev, err := decodeFirstMetadata(existing)
	if err != nil {
		return fmt.Errorf("decode existing metadata: %w", err)
	}

	ref.podClaimName = prev.PodClaimName

	generation := prev.Generation + 1
	dm := w.buildDeviceMetadata(ref, generation, requestName, devices)

	data, err := w.encodeMetadataStream(dm)
	if err != nil {
		return err
	}

	if err := w.fileOps.WriteFile(filePath, data, metadataFilePerms); err != nil {
		return fmt.Errorf("write metadata file: %w", err)
	}

	return nil
}

// writeMetadataFile writes a single metadata file for one request in a claim.
// The file is a JSON stream containing the metadata encoded once per
// configured API version. baseRequestName is used for the file path;
// requestRef (which may include a subrequest name) is recorded in the
// metadata content.
func (w *metadataWriter) writeMetadataFile(
	ref claimRef,
	baseRequestName string,
	requestRef string,
	devices []Device,
) error {
	dm := w.buildDeviceMetadata(ref, 1, requestRef, devices)

	data, err := w.encodeMetadataStream(dm)
	if err != nil {
		return err
	}

	filePath := w.metadataFilePath(ref.namespace, ref.name, baseRequestName)
	if err := w.fileOps.MkdirAll(filepath.Dir(filePath), metadataDirPerms); err != nil {
		return fmt.Errorf("create metadata directory: %w", err)
	}

	if err := w.fileOps.WriteFile(filePath, data, metadataFilePerms); err != nil {
		return fmt.Errorf("write metadata file: %w", err)
	}

	return nil
}

// buildDeviceMetadata constructs the internal DeviceMetadata from claim info
// and device data. The internal type is version-agnostic; per-version
// encoders handle conversion to the target API version during serialization.
func (w *metadataWriter) buildDeviceMetadata(
	ref claimRef,
	generation int64,
	requestName string,
	devices []Device,
) *metadata.DeviceMetadata {
	metadataDevices := make([]metadata.Device, 0, len(devices))
	for _, dev := range devices {
		d := metadata.Device{
			Driver: w.driverName,
			Pool:   dev.PoolName,
			Name:   dev.DeviceName,
		}
		if dev.Metadata != nil {
			if dev.Metadata.Attributes != nil {
				d.Attributes = make(map[resourceapi.QualifiedName]resourceapi.DeviceAttribute, len(dev.Metadata.Attributes))
				for k, v := range dev.Metadata.Attributes {
					d.Attributes[resourceapi.QualifiedName(k)] = v
				}
			}
			d.NetworkData = dev.Metadata.NetworkData
		}
		metadataDevices = append(metadataDevices, d)
	}

	return &metadata.DeviceMetadata{
		ObjectMeta: metav1.ObjectMeta{
			Name:       ref.name,
			Namespace:  ref.namespace,
			UID:        ref.uid,
			Generation: generation,
		},
		PodClaimName: ref.podClaimName,
		Requests: []metadata.DeviceMetadataRequest{
			{
				Name:    requestName,
				Devices: metadataDevices,
			},
		},
	}
}

// encodeMetadataStream encodes the internal metadata object once per
// configured version and concatenates the results into a JSON stream.
func (w *metadataWriter) encodeMetadataStream(dm *metadata.DeviceMetadata) ([]byte, error) {
	var buf bytes.Buffer
	for _, gv := range w.versions {
		data, err := runtime.Encode(w.encoders[gv], dm)
		if err != nil {
			return nil, fmt.Errorf("encode metadata for %s: %w", gv, err)
		}
		buf.Write(data)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}

// writeCDISpec writes a CDI spec that bind-mounts the metadata file into the
// container. Returns the CDI device ID. See
// k8s.io/dynamic-resource-allocation/api/metadata for the container path layout.
func (w *metadataWriter) writeCDISpec(
	ref claimRef,
	claim *resourceapi.ResourceClaim,
	requestName string,
) (string, error) {
	deviceName := string(claim.UID) + "_" + requestName

	spec := &cdispec.Spec{
		Kind: w.driverName + "/metadata",
		Devices: []cdispec.Device{
			{
				Name: deviceName,
				ContainerEdits: cdispec.ContainerEdits{
					Mounts: []*cdispec.Mount{
						{
							HostPath:      w.metadataFilePath(claim.Namespace, claim.Name, requestName),
							ContainerPath: w.containerFilePath(ref, requestName),
							Options:       []string{"ro", "bind"},
						},
					},
				},
			},
		},
	}

	minVersion, err := cdispec.MinimumRequiredVersion(spec)
	if err != nil {
		return "", fmt.Errorf("determine CDI spec version: %w", err)
	}
	spec.Version = minVersion

	data, err := json.MarshalIndent(spec, "", "  ")
	if err != nil {
		return "", fmt.Errorf("marshal CDI spec: %w", err)
	}

	if err := w.fileOps.MkdirAll(w.cdiDir, metadataDirPerms); err != nil {
		return "", fmt.Errorf("create CDI directory: %w", err)
	}

	cdiPath := w.cdiSpecFilePath(claim.UID, requestName)
	if err := w.fileOps.WriteFile(cdiPath, data, metadataFilePerms); err != nil {
		return "", fmt.Errorf("write CDI spec file: %w", err)
	}

	return w.driverName + "/metadata=" + deviceName, nil
}

// Path helpers.

// claimMetadataDir returns the host directory for a claim's metadata files.
// Format: {pluginDataDir}/dra-device-metadata/{claimNs}_{claimName}/
func (w *metadataWriter) claimMetadataDir(claimNs, claimName string) string {
	return filepath.Join(w.pluginDataDir, metadataSubDir, claimNs+"_"+claimName)
}

// metadataFilePath returns the host path for a request's metadata file.
// Format: {pluginDataDir}/dra-device-metadata/{claimNs}_{claimName}/{requestName}/metadata.json
func (w *metadataWriter) metadataFilePath(claimNs, claimName, requestName string) string {
	return filepath.Join(w.claimMetadataDir(claimNs, claimName), requestName, "metadata.json")
}

// cdiSpecFilePath returns the path for the CDI spec file.
// Format: {cdiDir}/{driverName}_metadata_{claimUID}_{requestName}.json
func (w *metadataWriter) cdiSpecFilePath(claimUID types.UID, requestName string) string {
	return filepath.Join(w.cdiDir, fmt.Sprintf("%s_metadata_%s_%s.json", w.driverName, string(claimUID), requestName))
}

// containerFilePath returns the in-container path for a metadata file.
// See k8s.io/dynamic-resource-allocation/api/metadata for the full path layout.
func (w *metadataWriter) containerFilePath(ref claimRef, requestName string) string {
	if ref.podClaimName != nil && *ref.podClaimName != "" {
		return metadata.ResourceClaimTemplateFilePath(w.driverName, *ref.podClaimName, requestName)
	}
	return metadata.ResourceClaimFilePath(w.driverName, ref.name, requestName)
}

// UpdateRequestMetadata overwrites the metadata file for a specific
// request in a prepared claim, incrementing the metadata generation number.
//
// This is intended for drivers whose device attributes (e.g. IP addresses,
// interface names) only become known after pod sandbox creation. The driver
// initially returns devices without Metadata during PrepareResourceClaims,
// then calls UpdateRequestMetadata once the information is available.
//
// The devices slice should match the original PrepareResult for this request,
// now with their Metadata field populated.
func (d *Helper) UpdateRequestMetadata(
	ctx context.Context,
	claimNamespace, claimName string,
	claimUID types.UID,
	requestName string,
	devices []Device,
) error {
	if d.metadataWriter == nil {
		return fmt.Errorf("device metadata is not enabled")
	}
	ref := claimRef{
		namespace: claimNamespace,
		name:      claimName,
		uid:       claimUID,
	}
	return d.metadataWriter.updateRequestMetadata(ref, requestName, devices)
}
