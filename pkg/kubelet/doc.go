/*
Copyright 2014 The Kubernetes Authors.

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

// Package kubelet is the package that contains the libraries that drive the Kubelet binary.
// The kubelet is responsible for node level pod management.  It runs on each worker in the cluster.
//
// The kubelet cannot guarantee progress when the node is starved of resources.
// I/O contention can delay volume operations and disk usage accounting, and
// memory exhaustion can cause the operating system to kill the kubelet before
// eviction completes. Operators should monitor node resource pressure and
// reserve resources for system processes.
package kubelet
