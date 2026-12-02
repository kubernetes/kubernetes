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
	"encoding/json"
	"strings"
	"testing"
)

func TestFilterComparesJSONNumbers(t *testing.T) {
	var data interface{}
	if err := json.Unmarshal([]byte(`[{"id":"a","n":1},{"id":"b","n":2},{"id":"c","n":0}]`), &data); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		template string
		expect   string
	}{
		{`{[?(@.n>0)].id}`, "a b"},
		{`{[?(@.n==1)].id}`, "a"},
		{`{[?(@.n!=1)].id}`, "b c"},
		{`{[?(@.n>=2)].id}`, "b"},
		{`{[?(@.n<1)].id}`, "c"},
		{`{[?(@.n<=0)].id}`, "c"},
	}
	for _, test := range tests {
		t.Run(test.template, func(t *testing.T) {
			j := New("filter")
			if err := j.Parse(test.template); err != nil {
				t.Fatal(err)
			}
			buf := new(bytes.Buffer)
			if err := j.Execute(buf, data); err != nil {
				t.Fatalf("execute: %v", err)
			}
			if got := buf.String(); got != test.expect {
				t.Fatalf("got %q want %q", got, test.expect)
			}
		})
	}
}

func TestFilterComparesStructFloat(t *testing.T) {
	type item struct {
		ID    string
		Price float32
	}
	data := []item{{"cheap", 8.95}, {"pricey", 12.99}}
	j := New("filter")
	if err := j.Parse(`{[?(@.Price<10)].ID}`); err != nil {
		t.Fatal(err)
	}
	buf := new(bytes.Buffer)
	if err := j.Execute(buf, data); err != nil {
		t.Fatalf("execute: %v", err)
	}
	if got, want := buf.String(), "cheap"; got != want {
		t.Fatalf("got %q want %q", got, want)
	}
}

func TestFilterComparesIntFieldWithFloatLiteral(t *testing.T) {
	type item struct {
		ID string
		N  int
	}
	data := []item{{"a", 1}, {"b", 2}}
	j := New("filter")
	if err := j.Parse(`{[?(@.N==1.0)].ID}`); err != nil {
		t.Fatal(err)
	}
	buf := new(bytes.Buffer)
	if err := j.Execute(buf, data); err != nil {
		t.Fatalf("execute: %v", err)
	}
	if got, want := buf.String(), "a"; got != want {
		t.Fatalf("got %q want %q", got, want)
	}
}

func TestFilterComparesInt64Literal(t *testing.T) {
	data := []map[string]interface{}{
		{"id": "a", "n": int64(1)},
		{"id": "b", "n": int64(2)},
	}
	j := New("filter")
	if err := j.Parse(`{[?(@.n==1)].id}`); err != nil {
		t.Fatal(err)
	}
	buf := new(bytes.Buffer)
	if err := j.Execute(buf, data); err != nil {
		t.Fatalf("execute: %v", err)
	}
	if got, want := buf.String(), "a"; got != want {
		t.Fatalf("got %q want %q", got, want)
	}
}

func TestFilterRejectsNonNumericComparison(t *testing.T) {
	var data interface{}
	if err := json.Unmarshal([]byte(`[{"id":"a","n":"1"}]`), &data); err != nil {
		t.Fatal(err)
	}
	j := New("filter")
	if err := j.Parse(`{[?(@.n>0)].id}`); err != nil {
		t.Fatal(err)
	}
	err := j.Execute(new(bytes.Buffer), data)
	if err == nil || !strings.Contains(err.Error(), "incompatible types for comparison") {
		t.Fatalf("got error %v", err)
	}
}
