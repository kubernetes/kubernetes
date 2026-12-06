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

package jsonpath

import (
	"bytes"
	"testing"
)

func TestRangeRepeatedExecution(t *testing.T) {
	type execution struct {
		data any
		want string
	}
	suite := []struct {
		name             string
		expression       string
		jsonOutput       bool
		allowMissingKeys bool
		runs             []execution
	}{
		{
			name:       "nonempty and empty ranges",
			expression: `{range @[*]}{@}{","}{end}`,
			runs: []execution{
				{[]string{"a", "b"}, "a,b,"},
				{[]string{"c"}, "c,"},
				{[]string{}, ""},
				{[]string{"d", "e", "f"}, "d,e,f,"},
			},
		},
		{
			name:             "nested and adjacent ranges after an empty range",
			allowMissingKeys: true,
			expression:       `{range .groups[*]}[{range .items[*]}{@}{end}]{end}{range .suffix[*]}{@}{end}!`,
			runs: []execution{
				{map[string]any{"groups": []map[string][]string{}, "suffix": []string{"a"}}, "a!"},
				{map[string]any{"groups": []map[string][]string{{"items": {"b", "c"}}, {"items": {}}, {"items": {"d"}}}, "suffix": []string{"e", "f"}}, "[bc][][d]ef!"},
			},
		},
		{
			name:       "JSON output",
			expression: `{range @[*]}{@}{end}`,
			jsonOutput: true,
			runs: []execution{
				{[]string{"a", "b"}, "[\n    \"a\"\n]\n[\n    \"b\"\n]\n"},
				{[]string{"c"}, "[\n    \"c\"\n]\n"},
			},
		},
	}

	for _, test := range suite {
		t.Run(test.name, func(t *testing.T) {
			j := New("range-reuse").AllowMissingKeys(test.allowMissingKeys)
			if err := j.Parse(test.expression); err != nil {
				t.Fatal(err)
			}
			j.EnableJSONOutput(test.jsonOutput)
			for i, run := range test.runs {
				var output bytes.Buffer
				if err := j.Execute(&output, run.data); err != nil {
					t.Fatalf("execution %d returned %v", i+1, err)
				}
				if got := output.String(); got != run.want {
					t.Errorf("execution %d: output %q, want %q", i+1, got, run.want)
				}
			}
		})
	}
}

func TestRangeExecutionAfterError(t *testing.T) {
	j := New("range-reuse").AllowMissingKeys(false)
	if err := j.Parse(`{range @[*]}{.name}{","}{end}`); err != nil {
		t.Fatal(err)
	}

	var output bytes.Buffer
	err := j.Execute(&output, []map[string]string{{"name": "before-error"}, {}})
	if err == nil || err.Error() != "name is not found" {
		t.Fatalf("first execution returned %v, want name is not found", err)
	}
	if output.Len() != 0 {
		t.Fatalf("first execution wrote %q", output.String())
	}
	if err := j.Execute(&output, []map[string]string{{"name": "a"}, {"name": "b"}}); err != nil {
		t.Fatalf("second execution returned %v", err)
	}
	if got := output.String(); got != "a,b," {
		t.Errorf("second execution: output %q, want %q", got, "a,b,")
	}
}
