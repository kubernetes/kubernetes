/*
Copyright 2026 The Kubernetes Authors.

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

package sysctl

import "testing"

func TestNewAllowlist(t *testing.T) {
	valid := [][]string{
		{"kernel.msgmax", "kernel.sem"},
		{"kernel.msg*", "net.ipv4.ip_local_port_range"},
		{"user.max_user_namespaces"},
	}
	for _, patterns := range valid {
		if _, err := NewAllowlist(patterns); err != nil {
			t.Errorf("NewAllowlist(%v) returned unexpected error: %v", patterns, err)
		}
	}

	invalid := [][]string{
		{" kernel.msgmax"},
		{"kernel.msgmax "},
		{"net.*.foo"},
		{"net.*/foo"},
		{"foo"},
		{"foo*"},
	}
	for _, patterns := range invalid {
		if _, err := NewAllowlist(patterns); err == nil {
			t.Errorf("NewAllowlist(%v) expected an error", patterns)
		}
	}
}

func TestAllowlistValidate(t *testing.T) {
	allowlist, err := NewAllowlist([]string{
		"kernel.msgmax",
		"kernel.sem",
		"net.ipv4.ip_local_port_range",
		"user.max_user_namespaces",
	})
	if err != nil {
		t.Fatalf("NewAllowlist returned unexpected error: %v", err)
	}

	tests := []struct {
		name             string
		sysctl           string
		hostNet, hostIPC bool
		hostUsers        bool
		wantErr          bool
	}{
		{name: "kernel sysctl", sysctl: "kernel.msgmax"},
		{name: "slash notation", sysctl: "kernel/sem"},
		{name: "net sysctl with host network", sysctl: "net.ipv4.ip_local_port_range", hostNet: true, wantErr: true},
		{name: "ipc sysctl with host IPC", sysctl: "kernel.msgmax", hostIPC: true, wantErr: true},
		{name: "user namespace sysctl with host users", sysctl: "user.max_user_namespaces", hostUsers: true, wantErr: true},
		{name: "user namespace sysctl without host users", sysctl: "user.max_user_namespaces", hostUsers: false},
		{name: "unknown sysctl", sysctl: "kernel.unknown", wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := allowlist.Validate(tc.sysctl, tc.hostNet, tc.hostIPC, tc.hostUsers)
			if tc.wantErr && err == nil {
				t.Errorf("Validate(%q) expected an error", tc.sysctl)
			}
			if !tc.wantErr && err != nil {
				t.Errorf("Validate(%q) returned unexpected error: %v", tc.sysctl, err)
			}
		})
	}
}
