/*
Copyright 2026 The Kubernetes Authors.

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

package phases

import (
	"fmt"

	"k8s.io/klog/v2"

	"k8s.io/kubernetes/cmd/kubeadm/app/cmd/options"
	"k8s.io/kubernetes/cmd/kubeadm/app/cmd/phases/workflow"
	"k8s.io/kubernetes/cmd/kubeadm/app/util/errors"
)

// NewRemoveETCDMemberDirPhase creates a kubeadm workflow phase that deletes the contents of
// the local etcd member data directory.
func NewRemoveETCDMemberDirPhase() workflow.Phase {
	return workflow.Phase{
		Name:  "remove-etcd-member-dir",
		Short: "Delete the contents of the local etcd member data directory.",
		Long: "Delete the contents of the local etcd member data directory. It runs after the " +
			"cleanup-node phase, so that the local etcd member still serves the API server while " +
			"the container runtime tears down the pod network. It does nothing when the " +
			"remove-etcd-member phase was skipped.",
		Run: runRemoveETCDMemberDirPhase,
		InheritFlags: []string{
			options.DryRun,
		},
	}
}

func runRemoveETCDMemberDirPhase(c workflow.RunData) error {
	r, ok := c.(resetData)
	if !ok {
		return errors.New("remove-etcd-member-dir phase invoked with an invalid data struct")
	}

	// The remove-etcd-member phase records the directory. An empty value means it did not
	// run, so there is nothing to delete, and skipping remove-etcd-member keeps the etcd data
	// exactly as it did before this phase existed. Resolving the directory here instead would
	// read the default one, because cleanup-node has already deleted the etcd manifest.
	etcdDataDir := r.EtcdDataDir()
	if etcdDataDir == "" {
		klog.V(1).Infoln("[reset] No etcd data directory was recorded, skipping")
		return nil
	}

	if r.DryRun() {
		fmt.Printf("[dryrun] Would delete contents of the etcd data directory: %v\n", etcdDataDir)
		return nil
	}

	if err := CleanDir(etcdDataDir); err != nil {
		klog.Warningf("[reset] Failed to delete contents of the etcd directory: %q, error: %v", etcdDataDir, err)
		return nil
	}
	fmt.Printf("[reset] Deleted contents of the etcd data directory: %v\n", etcdDataDir)

	return nil
}
