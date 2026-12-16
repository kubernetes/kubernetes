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
	"fmt"
	"sync"
	"testing"
)

// TestFindResultsConcurrent evaluates one parsed *JSONPath from many goroutines
// and checks every result matches the single-threaded output. Run with the race
// detector:
//
//	go test -race -run TestFindResultsConcurrent ./staging/src/k8s.io/client-go/util/jsonpath/...
func TestFindResultsConcurrent(t *testing.T) {
	data := map[string]interface{}{
		"items": []interface{}{
			map[string]interface{}{"name": "a"},
			map[string]interface{}{"name": "b"},
			map[string]interface{}{"name": "c"},
		},
	}

	tests := []struct {
		name     string
		template string
		want     string
	}{
		{
			name:     "range with inner braces",
			template: `{range .items[*]}{.name},{end}`,
			want:     "a,b,c,",
		},
		{
			// tableconvertor-style column wrapping
			name:     "bare range keyword",
			template: fmt.Sprintf("{%s}", `.items range .items[*].name`),
			want:     "",
		},
	}

	parse := func(t *testing.T, template string) *JSONPath {
		jp := New("concurrent")
		if err := jp.Parse(template); err != nil {
			t.Fatalf("parse: %v", err)
		}
		jp.AllowMissingKeys(true)
		return jp
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// Baseline on a separate instance; shared jp is first used concurrently.
			var want bytes.Buffer
			if err := parse(t, tc.template).Execute(&want, data); err != nil {
				t.Fatalf("baseline execute: %v", err)
			}
			if want.String() != tc.want {
				t.Fatalf("baseline: got %q want %q", want.String(), tc.want)
			}

			// One shared, pre-parsed template.
			jp := parse(t, tc.template)

			const (
				goroutines = 64
				iterations = 500
			)
			var wg sync.WaitGroup
			start := make(chan struct{})
			errs := make(chan error, goroutines)

			for g := 0; g < goroutines; g++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					defer func() {
						if r := recover(); r != nil {
							errs <- fmt.Errorf("panic during concurrent FindResults: %v", r)
						}
					}()
					<-start // release all goroutines together
					for i := 0; i < iterations; i++ {
						var got bytes.Buffer
						if err := jp.Execute(&got, data); err != nil {
							errs <- fmt.Errorf("execute: %w", err)
							return
						}
						if got.String() != want.String() {
							errs <- fmt.Errorf("torn result: got %q want %q", got.String(), want.String())
							return
						}
					}
				}()
			}
			close(start)
			wg.Wait()
			close(errs)

			for err := range errs {
				t.Fatal(err)
			}
		})
	}
}
