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

package metrics

import "testing"

const currentExecutingSeatsMetadata = `# HELP apiserver_flowcontrol_current_executing_seats [BETA] Concurrency (number of seats) occupied by the currently executing (initial stage for a WATCH, any stage otherwise) requests in the API Priority and Fairness subsystem
# TYPE apiserver_flowcontrol_current_executing_seats gauge
`

func TestAddSeatConcurrencyInUse(t *testing.T) {
	Register()

	for _, tc := range []struct {
		name   string
		deltas []int
		want   string
	}{
		{
			name:   "multi-seat request",
			deltas: []int{3},
			want:   `apiserver_flowcontrol_current_executing_seats{flow_schema="schema-a",priority_level="priority-a"} 3`,
		},
		{
			name:   "accumulate requests",
			deltas: []int{3, 2},
			want:   `apiserver_flowcontrol_current_executing_seats{flow_schema="schema-a",priority_level="priority-a"} 5`,
		},
		{
			name:   "release one request",
			deltas: []int{3, 2, -3},
			want:   `apiserver_flowcontrol_current_executing_seats{flow_schema="schema-a",priority_level="priority-a"} 2`,
		},
		{
			name:   "release all requests",
			deltas: []int{3, 2, -3, -2},
			want:   `apiserver_flowcontrol_current_executing_seats{flow_schema="schema-a",priority_level="priority-a"} 0`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			apiserverCurrentExecutingSeats.Reset()
			t.Cleanup(apiserverCurrentExecutingSeats.Reset)

			for _, delta := range tc.deltas {
				AddSeatConcurrencyInUse("priority-a", "schema-a", delta)
			}

			if err := GatherAndCompare(currentExecutingSeatsMetadata+tc.want+"\n", "apiserver_flowcontrol_current_executing_seats"); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestAddSeatConcurrencyInUseLabelIsolation(t *testing.T) {
	Register()
	apiserverCurrentExecutingSeats.Reset()
	t.Cleanup(apiserverCurrentExecutingSeats.Reset)

	AddSeatConcurrencyInUse("priority-a", "schema-a", 3)
	AddSeatConcurrencyInUse("priority-a", "schema-b", 5)
	AddSeatConcurrencyInUse("priority-b", "schema-a", 7)
	AddSeatConcurrencyInUse("priority-a", "schema-a", -1)

	want := currentExecutingSeatsMetadata + `apiserver_flowcontrol_current_executing_seats{flow_schema="schema-a",priority_level="priority-a"} 2
apiserver_flowcontrol_current_executing_seats{flow_schema="schema-b",priority_level="priority-a"} 5
apiserver_flowcontrol_current_executing_seats{flow_schema="schema-a",priority_level="priority-b"} 7
`
	if err := GatherAndCompare(want, "apiserver_flowcontrol_current_executing_seats"); err != nil {
		t.Fatal(err)
	}
}
