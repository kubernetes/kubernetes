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

package printers

import (
	"bytes"
	"testing"

	corev1 "k8s.io/api/core/v1"
)

func TestJSONPathPrinterRepeatedRange(t *testing.T) {
	printer, err := NewJSONPathPrinter(`{range .spec.containers[*]}{.name}{"\n"}{end}`)
	if err != nil {
		t.Fatal(err)
	}
	printer.AllowMissingKeys(true)
	for _, name := range []string{"first", "second"} {
		pod := &corev1.Pod{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: name}}}}
		var output bytes.Buffer
		if err := printer.PrintObj(pod, &output); err != nil {
			t.Fatalf("printing %s: %v", name, err)
		}
		if got, want := output.String(), name+"\n"; got != want {
			t.Errorf("printing %s: output %q, want %q", name, got, want)
		}
	}
}
