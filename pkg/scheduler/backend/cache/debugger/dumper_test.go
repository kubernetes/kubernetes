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

package debugger

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"go.uber.org/zap/zapcore"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	componentbasejson "k8s.io/component-base/logs/json"
	"k8s.io/klog/v2/textlogger"
	fwk "k8s.io/kube-scheduler/framework"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	"k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
)

func testDumper(t *testing.T) *CacheDumper {
	t.Helper()
	metrics.Register()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	cache := internalcache.New(ctx, nil, false, false)
	q := queue.NewTestQueue(ctx, func(_, _ fwk.QueuedEntityInfo) bool { return false })
	cache.AddNode(textlogger.NewLogger(textlogger.NewConfig()), &v1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: "node-1"},
		Status:     v1.NodeStatus{Allocatable: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")}},
	})
	if err := cache.AddPod(textlogger.NewLogger(textlogger.NewConfig()), &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "web-0", Namespace: "default", UID: types.UID("a1b2")},
		Spec:       v1.PodSpec{NodeName: "node-1", Containers: []v1.Container{{Name: "web", Image: "example"}}},
		Status:     v1.PodStatus{Phase: v1.PodRunning},
	}); err != nil {
		t.Fatal(err)
	}
	q.Add(ctx, &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "pending-0", Namespace: "default", UID: types.UID("e5f6")},
		Status:     v1.PodStatus{NominatedNodeName: "node-1"},
	})
	return &CacheDumper{cache: cache, podQueue: q}
}

func sampleNodes() nodeDumps {
	return nodeDumps{{
		Name:        "node-1",
		Deleted:     false,
		Requested:   resourceDump{MilliCPU: 1500, Memory: 2147483648},
		Allocatable: resourceDump{MilliCPU: 4000, Memory: 8589934592},
		Pods: podDumps{
			{Name: "web-0", Namespace: "default", UID: "a1b2", Phase: v1.PodRunning},
		},
		NominatedPods: podDumps{
			{Name: "batch-9", Namespace: "default", UID: "e5f6", Phase: v1.PodPending, NominatedNode: "node-1"},
		},
	}}
}

// TestDumpNodesTextFormat verifies the text backend renders nodes as the
// readable multi-line value (via String), using klog's line-continuation.
func TestDumpNodesTextFormat(t *testing.T) {
	var buf bytes.Buffer
	logger := textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(&buf)))
	testDumper(t).DumpAll(logger)

	out := buf.String()
	t.Logf("text output:\n%s", out)
	for _, want := range []string{
		"nodes=<",           // multi-line value delimiter
		"Node name: node-1", // human-readable field
		"name: web-0",       // scheduled pod
		"pending-0",         // queued pod
	} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q", want)
		}
	}
	// Must NOT be a flattened single-line escaped string.
	if strings.Contains(out, `nodes="`) {
		t.Errorf("nodes was emitted as a quoted string, expected multi-line block:\n%s", out)
	}
}

func TestDumpStrings(t *testing.T) {
	nodes := sampleNodes()
	const podText = "name: web-0, namespace: default, uid: a1b2, phase: Running, nominated node: "
	const nominatedText = "name: batch-9, namespace: default, uid: e5f6, phase: Pending, nominated node: node-1"
	const nodeText = "Node name: node-1\n" +
		"Deleted: false\n" +
		"Requested Resources: {MilliCPU:1500 Memory:2147483648 EphemeralStorage:0 AllowedPodNumber:0 ScalarResources:map[]}\n" +
		"Allocatable Resources: {MilliCPU:4000 Memory:8589934592 EphemeralStorage:0 AllowedPodNumber:0 ScalarResources:map[]}\n" +
		"Scheduled Pods(number: 1):\n" + podText + "\n" +
		"Nominated Pods(number: 1):\n" + nominatedText + "\n"
	for _, tc := range []struct {
		name, got, want string
	}{
		{"podDump", nodes[0].Pods[0].String(), podText},
		{"podDumps", nodes[0].Pods.String(), podText + "\n"},
		{"nodeDump", nodes[0].String(), nodeText},
		{"nodeDumps", nodes.String(), nodeText},
		{"multiple nodeDumps", nodeDumps{nodes[0], nodes[0]}.String(), nodeText + "\n\n" + nodeText},
		{"empty podDumps", (podDumps{}).String(), ""},
		{"empty nodeDumps", (nodeDumps{}).String(), ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.got != tc.want {
				t.Errorf("got:\n%q\nwant:\n%q", tc.got, tc.want)
			}
		})
	}
}

// TestDumpNodesJSONFormat verifies the JSON backend (zap/zapr) encodes nodes as
// a nested array of structs (via MarshalLog), not as an escaped string.
func TestDumpNodesJSONFormat(t *testing.T) {
	var buf bytes.Buffer
	logger, _ := componentbasejson.NewJSONLogger(0, zapcore.AddSync(&buf), nil, nil)
	testDumper(t).DumpAll(logger)

	out := buf.Bytes()
	t.Logf("json output:\n%s", out)

	var entry struct {
		Msg   string `json:"msg"`
		Nodes []struct {
			Name        string `json:"name"`
			Deleted     bool   `json:"deleted"`
			Allocatable struct {
				MilliCPU int64 `json:"milliCPU"`
			} `json:"allocatable"`
			Pods []struct {
				Name string `json:"name"`
			} `json:"pods"`
		} `json:"nodes"`
	}
	lines := bytes.Split(bytes.TrimSpace(out), []byte("\n"))
	if len(lines) != 2 {
		t.Fatalf("expected node and queue log entries, got %d: %s", len(lines), out)
	}
	if err := json.Unmarshal(lines[0], &entry); err != nil {
		t.Fatalf("node log entry is not structured JSON: %v\n%s", err, lines[0])
	}
	if len(entry.Nodes) != 1 {
		t.Fatalf("expected 1 node, got %d", len(entry.Nodes))
	}
	n := entry.Nodes[0]
	if entry.Msg != "Dump of cached NodeInfo" || n.Name != "node-1" || n.Allocatable.MilliCPU != 4000 || len(n.Pods) != 1 || n.Pods[0].Name != "web-0" {
		t.Errorf("nodes not encoded as queryable struct: %+v", n)
	}
	var queueEntry struct {
		Msg  string `json:"msg"`
		Pods []struct {
			Name string `json:"name"`
		} `json:"pods"`
	}
	if err := json.Unmarshal(lines[1], &queueEntry); err != nil {
		t.Fatalf("queue log entry is not structured JSON: %v\n%s", err, lines[1])
	}
	if queueEntry.Msg != "Dump of scheduling queue" || len(queueEntry.Pods) != 1 || queueEntry.Pods[0].Name != "pending-0" {
		t.Errorf("queue pods not encoded as queryable structs: %+v", queueEntry.Pods)
	}
}
