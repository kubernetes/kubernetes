/*
Copyright 2019 The Kubernetes Authors.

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

package printers

import (
	"bytes"
	"testing"

	v1 "k8s.io/api/core/v1"
	schedulingv1 "k8s.io/api/scheduling/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
)

func TestPrinters(t *testing.T) {
	om := func(name string) metav1.ObjectMeta { return metav1.ObjectMeta{Name: name} }

	jsonpathPrinter, err := NewJSONPathPrinter("{.metadata.name}")
	if err != nil {
		t.Fatal(err)
	}

	objects := map[string]runtime.Object{
		"pod":             &v1.Pod{ObjectMeta: om("pod")},
		"emptyPodList":    &v1.PodList{},
		"nonEmptyPodList": &v1.PodList{Items: []v1.Pod{{}}},
		"endpoints": &v1.Endpoints{
			Subsets: []v1.EndpointSubset{{
				Addresses: []v1.EndpointAddress{{IP: "127.0.0.1"}, {IP: "localhost"}},
				Ports:     []v1.EndpointPort{{Port: 8080}},
			}}},
	}

	// Set of strings representing objects that should produce an error.
	expectedErrors := sets.New[string]("emptyPodList", "nonEmptyPodList", "endpoints")

	for oName, obj := range objects {
		b := &bytes.Buffer{}
		if err := jsonpathPrinter.PrintObj(obj, b); err != nil {
			if expectedErrors.Has(oName) {
				// expected error
				continue
			}
			t.Errorf("JSONPathPrinter error object '%v'; error: '%v'", oName, err)
		}
	}

	// rerun tests with JSONOutput enabled
	jsonpathPrinter.EnableJSONOutput(true)

	for oName, obj := range objects {
		b := &bytes.Buffer{}
		if err := jsonpathPrinter.PrintObj(obj, b); err != nil {
			if expectedErrors.Has(oName) {
				// expected error
				continue
			}
			t.Errorf("JSONPathPrinter jsonOutput error object '%v'; error: '%v'", oName, err)
		}
	}
}

// Typed objects, such as those built by kubectl create --dry-run=client, are
// round-tripped through JSON before the template runs. Their integers must
// print the way -o json prints them and still match filters written with
// either integer or decimal literals.
func TestJSONPathPrinterTypedObjectNumbers(t *testing.T) {
	priorityClass := &schedulingv1.PriorityClass{
		ObjectMeta: metav1.ObjectMeta{Name: "high"},
		Value:      1000000,
	}
	activeDeadlineSeconds := int64(1<<53 + 1)
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "demo"},
		Spec: v1.PodSpec{
			ActiveDeadlineSeconds: &activeDeadlineSeconds,
			Containers: []v1.Container{{
				Name: "demo",
				Ports: []v1.ContainerPort{
					{Name: "http", ContainerPort: 80},
					{Name: "metrics", ContainerPort: 9090},
				},
			}},
		},
	}

	tests := []struct {
		name     string
		template string
		obj      runtime.Object
		want     string
	}{
		{"integer of a million", "{.value}", priorityClass, "1000000"},
		{"integer above 2^53", "{.spec.activeDeadlineSeconds}", pod, "9007199254740993"},
		{"filter with integer literal", "{.spec.containers[0].ports[?(@.containerPort==80)].name}", pod, "http"},
		{"filter with decimal literal", "{.spec.containers[0].ports[?(@.containerPort==80.0)].name}", pod, "http"},
		{"ordering filter with decimal literal", "{.spec.containers[0].ports[?(@.containerPort>80.5)].name}", pod, "metrics"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := NewJSONPathPrinter(tt.template)
			if err != nil {
				t.Fatal(err)
			}
			var buf bytes.Buffer
			if err := p.PrintObj(tt.obj, &buf); err != nil {
				t.Fatal(err)
			}
			if got := buf.String(); got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}
