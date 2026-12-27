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

package kuberc

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/cli-runtime/pkg/genericclioptions"
	"k8s.io/cli-runtime/pkg/genericiooptions"
	v1 "k8s.io/kubectl/pkg/config/v1"
	"sigs.k8s.io/yaml"
)

func TestViewOptions_Run(t *testing.T) {
	kubercContent := `apiVersion: kubectl.config.k8s.io/v1
kind: Preference
defaults:
- command: get
  options:
  - name: output
    default: wide
aliases:
- name: getn
  command: get
  prependArgs:
  - nodes
`

	expectedPref := &v1.Preference{
		TypeMeta: metav1.TypeMeta{
			APIVersion: "kubectl.config.k8s.io/v1",
			Kind:       "Preference",
		},
		Defaults: []v1.CommandDefaults{
			{
				Command: "get",
				Options: []v1.CommandOptionDefault{
					{
						Name:    "output",
						Default: "wide",
					},
				},
			},
		},
		Aliases: []v1.AliasOverride{
			{
				Name:        "getn",
				Command:     "get",
				PrependArgs: []string{"nodes"},
			},
		},
	}

	tests := []struct {
		name         string
		outputFormat string
	}{
		{
			name:         "yaml output",
			outputFormat: "yaml",
		},
		{
			name:         "json output",
			outputFormat: "json",
		},
	}

	t.Run("declining to generate a default kuberc", func(t *testing.T) {
		tmpDir := t.TempDir()
		kubercPath := filepath.Join(tmpDir, "kuberc")

		streams, in, out, _ := genericiooptions.NewTestIOStreams()
		in.WriteString("n\n")
		o := &ViewOptions{
			KubeRCFile: kubercPath,
			PrintFlags: genericclioptions.NewPrintFlags("").WithDefaultOutput("yaml"),
			IOStreams:  streams,
		}

		if err := o.Run(); err != nil {
			t.Fatalf("Run() unexpected error = %v", err)
		}
		if _, err := os.Stat(kubercPath); !os.IsNotExist(err) {
			t.Errorf("expected no kuberc file to be created, stat returned: %v", err)
		}
		if got := out.String(); !strings.Contains(got, "kuberc file not found") {
			t.Errorf("expected the missing-file notice in output, got: %q", got)
		}
	})

	t.Run("accepting to generate a default kuberc", func(t *testing.T) {
		tmpDir := t.TempDir()
		kubercPath := filepath.Join(tmpDir, "kuberc")

		streams, in, out, _ := genericiooptions.NewTestIOStreams()
		in.WriteString("y\n")
		o := &ViewOptions{
			KubeRCFile: kubercPath,
			PrintFlags: genericclioptions.NewPrintFlags("").WithDefaultOutput("yaml"),
			IOStreams:  streams,
		}

		if err := o.Run(); err != nil {
			t.Fatalf("Run() unexpected error = %v", err)
		}
		if _, err := os.Stat(kubercPath); err != nil {
			t.Fatalf("expected kuberc file to be created, stat returned: %v", err)
		}
		expectedOutput := fmt.Sprintf(`kuberc file not found at %s
Would you like to generate a default kuberc file with recommended options? (y/N): Updated %s
aliases: []
apiVersion: kubectl.config.k8s.io/v1
defaults:
- command: apply
  options:
  - default: "true"
    name: server-side
- command: delete
  options:
  - default: "true"
    name: interactive
kind: Preference
`, kubercPath, kubercPath)
		if diff := cmp.Diff(expectedOutput, out.String()); diff != "" {
			t.Errorf("output mismatch (-expected +got):\n%s", diff)
		}
	})

	t.Run("existing empty kuberc file", func(t *testing.T) {
		tmpDir := t.TempDir()
		kubercPath := filepath.Join(tmpDir, "kuberc")
		if err := os.WriteFile(kubercPath, nil, 0644); err != nil {
			t.Fatalf("failed to write empty kuberc file: %v", err)
		}

		streams, _, out, _ := genericiooptions.NewTestIOStreams()
		o := &ViewOptions{
			KubeRCFile: kubercPath,
			PrintFlags: genericclioptions.NewPrintFlags("").WithDefaultOutput("yaml"),
			IOStreams:  streams,
		}

		if err := o.Run(); err != nil {
			t.Fatalf("Run() unexpected error = %v", err)
		}

		expectedOutput := `aliases: []
apiVersion: kubectl.config.k8s.io/v1
defaults: []
kind: Preference
`
		if diff := cmp.Diff(expectedOutput, out.String()); diff != "" {
			t.Errorf("output mismatch (-expected +got):\n%s", diff)
		}
	})

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tmpDir, err := os.MkdirTemp("", "kuberc-test-")
			if err != nil {
				t.Fatalf("failed to create temp dir: %v", err)
			}
			defer func() {
				os.RemoveAll(tmpDir) // nolint:errcheck
			}()

			kubercPath := filepath.Join(tmpDir, "kuberc")
			if err := os.WriteFile(kubercPath, []byte(kubercContent), 0644); err != nil {
				t.Fatalf("failed to write kuberc file: %v", err)
			}

			streams, _, out, _ := genericiooptions.NewTestIOStreams()
			o := &ViewOptions{
				KubeRCFile: kubercPath,
				PrintFlags: genericclioptions.NewPrintFlags("").WithDefaultOutput(tt.outputFormat),
				IOStreams:  streams,
			}

			err = o.Run()
			if err != nil {
				t.Fatalf("Run() unexpected error = %v", err)
			}

			// Unmarshal actual output to v1.Preference
			var actualPref v1.Preference
			if err := yaml.Unmarshal(out.Bytes(), &actualPref); err != nil {
				t.Fatalf("failed to unmarshal actual output: %v", err)
			}

			if diff := cmp.Diff(expectedPref, &actualPref); diff != "" {
				t.Errorf("Run() output mismatch (-expected +got):\n%s", diff)
			}
		})
	}
}
