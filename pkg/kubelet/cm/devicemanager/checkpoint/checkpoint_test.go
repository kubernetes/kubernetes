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

package checkpoint

import "testing"

// goldenCheckpoint is a kubelet_internal_checkpoint file. Its checksum is a hash
// of the k8s.io/utils/dump.ForHash rendering of the data, so a change in that
// rendering makes a new kubelet reject the checkpoints an old kubelet wrote.
const goldenCheckpoint = `{"Data":{"PodDeviceEntries":[{"PodUID":"pod1","ContainerName":"con1","ResourceName":"example.com/gpu","DeviceIDs":{"0":["dev1","dev2"],"1":["dev3"]},"AllocResp":"eyJlbnZzIjp7IkEiOiIxIn19"},{"PodUID":"pod2","ContainerName":"con2","ResourceName":"example.com/nic","DeviceIDs":{"-1":["dev9"]},"AllocResp":"cmVzcA=="}],"RegisteredDevices":{"example.com/gpu":["dev1","dev2","dev3"],"example.com/nic":["dev9"]}},"Checksum":1120233345}`

func TestChecksumIsStable(t *testing.T) {
	cp := New(nil, nil)
	if err := cp.UnmarshalCheckpoint([]byte(goldenCheckpoint)); err != nil {
		t.Fatalf("UnmarshalCheckpoint: %v", err)
	}
	if err := cp.VerifyChecksum(); err != nil {
		t.Fatalf("VerifyChecksum: %v", err)
	}

	entries, devices := cp.GetData()
	got, err := New(entries, devices).MarshalCheckpoint()
	if err != nil {
		t.Fatalf("MarshalCheckpoint: %v", err)
	}
	if string(got) != goldenCheckpoint {
		t.Errorf("MarshalCheckpoint:\n got %s\nwant %s", got, goldenCheckpoint)
	}
}
