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

package windows

import "testing"

func TestParseGmsaDomainIP(t *testing.T) {
	tests := []struct {
		name    string
		output  string
		wantIP  string
		wantErr bool
	}{
		{
			name: "valid nslookup output",
			output: "Server:\t\t10.96.0.10\r\n" +
				"Address:\t10.96.0.10#53\r\n\r\n" +
				"Name:\tk8sgmsa.lan\r\n" +
				"Address: 172.16.0.4\r\n\r\n",
			wantIP: "172.16.0.4",
		},
		{
			name:    "empty output does not panic",
			output:  "",
			wantErr: true,
		},
		{
			name:    "domain missing does not panic",
			output:  "Server:\t\t10.96.0.10\r\nAddress:\t10.96.0.10#53\r\n",
			wantErr: true,
		},
		{
			name:    "domain present without IP",
			output:  "*** 10.96.0.10 can't find k8sgmsa.lan: Non-existent domain\r\n",
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ip, err := parseGmsaDomainIP(tc.output)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got IP %q", ip)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if ip != tc.wantIP {
				t.Fatalf("got IP %q, want %q", ip, tc.wantIP)
			}
		})
	}
}
