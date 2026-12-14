/*
Copyright 2015 The Kubernetes Authors.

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

package helper

import (
	"strings"
	"testing"

	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/kubernetes/pkg/apis/core"
)

func TestSemantic(t *testing.T) {
	table := []struct {
		a, b        interface{}
		shouldEqual bool
	}{
		{resource.MustParse("0"), resource.Quantity{}, true},
		{resource.Quantity{}, resource.MustParse("0"), true},
		{resource.Quantity{}, resource.MustParse("1m"), false},
		{
			resource.NewQuantity(5, resource.BinarySI),
			resource.NewQuantity(5, resource.DecimalSI),
			true,
		},
		{resource.MustParse("2m"), resource.MustParse("1m"), false},
	}

	for index, item := range table {
		if e, a := item.shouldEqual, Semantic.DeepEqual(item.a, item.b); e != a {
			t.Errorf("case[%d], expected %v, got %v.", index, e, a)
		}
	}
}

func TestIsStandardResource(t *testing.T) {
	testCases := []struct {
		input  string
		output bool
	}{
		{"cpu", true},
		{"memory", true},
		{"disk", false},
		{"blah", false},
		{"x.y.z", false},
		{"hugepages-2Mi", true},
		{"requests.hugepages-2Mi", true},
		{"pids", false},
	}
	for i, tc := range testCases {
		if IsStandardResourceName(core.ResourceName(tc.input)) != tc.output {
			t.Errorf("case[%d], input: %s, expected: %t, got: %t", i, tc.input, tc.output, !tc.output)
		}
	}
}

func TestIsStandardContainerResource(t *testing.T) {
	testCases := []struct {
		input  string
		output bool
	}{
		{"cpu", true},
		{"memory", true},
		{"disk", false},
		{"hugepages-2Mi", true},
		{"pids", false},
	}
	for i, tc := range testCases {
		if IsStandardContainerResourceName(core.ResourceName(tc.input)) != tc.output {
			t.Errorf("case[%d], input: %s, expected: %t, got: %t", i, tc.input, tc.output, !tc.output)
		}
	}
}

func TestIsNodeAllocatableResource(t *testing.T) {
	testCases := []struct {
		input  string
		output bool
	}{
		{"cpu", true},
		{"memory", true},
		{"ephemeral-storage", true},
		{"hugepages-2Mi", true},
		{"disk", false},
		{"blah", false},
	}
	for i, tc := range testCases {
		if IsNodeAllocatableResourceName(core.ResourceName(tc.input)) != tc.output {
			t.Errorf("case[%d], input: %s, expected: %t, got: %t", i, tc.input, tc.output, !tc.output)
		}
	}
}

func TestGetAccessModesFromString(t *testing.T) {
	modes := GetAccessModesFromString("ROX")
	if !ContainsAccessMode(modes, core.ReadOnlyMany) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadOnlyMany, modes)
	}

	modes = GetAccessModesFromString("ROX,RWX")
	if !ContainsAccessMode(modes, core.ReadOnlyMany) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadOnlyMany, modes)
	}
	if !ContainsAccessMode(modes, core.ReadWriteMany) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadWriteMany, modes)
	}

	modes = GetAccessModesFromString("RWO,ROX,RWX")
	if !ContainsAccessMode(modes, core.ReadWriteOnce) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadWriteOnce, modes)
	}
	if !ContainsAccessMode(modes, core.ReadOnlyMany) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadOnlyMany, modes)
	}
	if !ContainsAccessMode(modes, core.ReadWriteMany) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadWriteMany, modes)
	}

	modes = GetAccessModesFromString("RWO,ROX,RWX,RWOP")
	if !ContainsAccessMode(modes, core.ReadWriteOnce) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadWriteOnce, modes)
	}
	if !ContainsAccessMode(modes, core.ReadOnlyMany) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadOnlyMany, modes)
	}
	if !ContainsAccessMode(modes, core.ReadWriteMany) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadWriteMany, modes)
	}
	if !ContainsAccessMode(modes, core.ReadWriteOncePod) {
		t.Errorf("Expected mode %s, but got %+v", core.ReadWriteOncePod, modes)
	}
}

func TestRemoveDuplicateAccessModes(t *testing.T) {
	modes := []core.PersistentVolumeAccessMode{
		core.ReadWriteOnce, core.ReadOnlyMany, core.ReadOnlyMany, core.ReadOnlyMany,
	}
	modes = removeDuplicateAccessModes(modes)
	if len(modes) != 2 {
		t.Errorf("Expected 2 distinct modes in set but found %v", len(modes))
	}
}

func TestIsHugePageResourceName(t *testing.T) {
	testCases := []struct {
		name   core.ResourceName
		result bool
	}{
		{
			name:   core.ResourceName("hugepages-2Mi"),
			result: true,
		},
		{
			name:   core.ResourceName("hugepages-1Gi"),
			result: true,
		},
		{
			name:   core.ResourceName("cpu"),
			result: false,
		},
		{
			name:   core.ResourceName("memory"),
			result: false,
		},
	}
	for _, testCase := range testCases {
		if testCase.result != IsHugePageResourceName(testCase.name) {
			t.Errorf("resource: %v expected result: %v", testCase.name, testCase.result)
		}
	}
}

func TestIsHugePageResourceValueDivisibleOverflow(t *testing.T) {
	testCases := []struct {
		desc     string
		name     core.ResourceName
		quantity string
		result   bool
	}{
		{"request at the int64 limit, page size 1", "hugepages-1", "9223372036854775807", true},
		{"request at the int64 limit, not a multiple", "hugepages-2Mi", "9223372036854775807", false},
		{"request past int64", "hugepages-2Mi", "9223372036854775808", false},
		{"request well past int64", "hugepages-2Mi", "1e30", false},
		{"request past int64, page size dividing MaxInt64", "hugepages-7", "9223372036854775808", false},
		{"negative request past int64", "hugepages-2Mi", "-1e30", false},
		{"page size whose milli value exceeds int64", "hugepages-16Pi", "16Pi", false},
		{"page size past int64", "hugepages-1e19", "1", false},
		{"page size well past int64", "hugepages-1e30", "1", false},
		{"page size below one byte", "hugepages-0.5", "1", false},
	}
	for _, testCase := range testCases {
		if testCase.result != IsHugePageResourceValueDivisible(testCase.name, resource.MustParse(testCase.quantity)) {
			t.Errorf("%s: resource: %v quantity: %v expected result: %v", testCase.desc, testCase.name, testCase.quantity, testCase.result)
		}
	}
}

func TestIsHugePageResourceValueDivisibleRounding(t *testing.T) {
	// Both operands are rounded to whole bytes before the comparison.
	testCases := []struct {
		desc     string
		name     core.ResourceName
		quantity string
		result   bool
	}{
		{"2Mi written in milli", "hugepages-2Mi", "2097152000m", true},
		{"half a byte below 2Mi rounds up to it", "hugepages-2Mi", "2097151500m", true},
		{"half a byte above 2Mi rounds away from it", "hugepages-2Mi", "2097152500m", false},
		{"page size with trailing zeros", "hugepages-17179869184.000000000", "34359738368", true},
		{"page size half a milli below 2 bytes", "hugepages-1.9995", "2", true},
	}
	for _, testCase := range testCases {
		if testCase.result != IsHugePageResourceValueDivisible(testCase.name, resource.MustParse(testCase.quantity)) {
			t.Errorf("%s: resource: %v quantity: %v expected result: %v", testCase.desc, testCase.name, testCase.quantity, testCase.result)
		}
	}
}

func TestIsHugePageResourceValueDivisible(t *testing.T) {
	testCases := []struct {
		name     core.ResourceName
		quantity resource.Quantity
		result   bool
	}{
		{
			name:     core.ResourceName("hugepages-2Mi"),
			quantity: resource.MustParse("4Mi"),
			result:   true,
		},
		{
			name:     core.ResourceName("hugepages-2Mi"),
			quantity: resource.MustParse("5Mi"),
			result:   false,
		},
		{
			name:     core.ResourceName("hugepages-1Gi"),
			quantity: resource.MustParse("2Gi"),
			result:   true,
		},
		{
			name:     core.ResourceName("hugepages-1Gi"),
			quantity: resource.MustParse("2.1Gi"),
			result:   false,
		},
		{
			name:     core.ResourceName("hugepages-1Mi"),
			quantity: resource.MustParse("2.1Mi"),
			result:   false,
		},
		{
			name:     core.ResourceName("hugepages-64Ki"),
			quantity: resource.MustParse("128Ki"),
			result:   true,
		},
		{
			name:     core.ResourceName("hugepages-"),
			quantity: resource.MustParse("128Ki"),
			result:   false,
		},
		{
			name:     core.ResourceName("hugepages"),
			quantity: resource.MustParse("128Ki"),
			result:   false,
		},
	}
	for _, testCase := range testCases {
		if testCase.result != IsHugePageResourceValueDivisible(testCase.name, testCase.quantity) {
			t.Errorf("resource: %v storage:%v expected result: %v", testCase.name, testCase.quantity, testCase.result)
		}
	}
}

func TestHugePageResourceName(t *testing.T) {
	testCases := []struct {
		pageSize resource.Quantity
		name     core.ResourceName
	}{
		{
			pageSize: resource.MustParse("2Mi"),
			name:     core.ResourceName("hugepages-2Mi"),
		},
		{
			pageSize: resource.MustParse("1Gi"),
			name:     core.ResourceName("hugepages-1Gi"),
		},
		{
			// verify we do not regress our canonical representation
			pageSize: *resource.NewQuantity(int64(2097152), resource.BinarySI),
			name:     core.ResourceName("hugepages-2Mi"),
		},
	}
	for _, testCase := range testCases {
		if result := HugePageResourceName(testCase.pageSize); result != testCase.name {
			t.Errorf("pageSize: %v, expected: %v, but got: %v", testCase.pageSize.String(), testCase.name, result.String())
		}
	}
}

func TestHugePageSizeFromResourceName(t *testing.T) {
	testCases := []struct {
		name      core.ResourceName
		expectErr bool
		pageSize  resource.Quantity
	}{
		{
			name:      core.ResourceName("hugepages-2Mi"),
			pageSize:  resource.MustParse("2Mi"),
			expectErr: false,
		},
		{
			name:      core.ResourceName("hugepages-1Gi"),
			pageSize:  resource.MustParse("1Gi"),
			expectErr: false,
		},
		{
			name:      core.ResourceName("hugepages-bad"),
			expectErr: true,
		},
	}
	for _, testCase := range testCases {
		value, err := HugePageSizeFromResourceName(testCase.name)
		if testCase.expectErr && err == nil {
			t.Errorf("Expected an error for %v", testCase.name)
		} else if !testCase.expectErr && err != nil {
			t.Errorf("Unexpected error for %v, got %v", testCase.name, err)
		} else if testCase.pageSize.Value() != value.Value() {
			t.Errorf("Unexpected pageSize for resource %v got %v", testCase.name, value.String())
		}
	}
}

func TestIsOvercommitAllowed(t *testing.T) {
	testCases := []struct {
		name    core.ResourceName
		allowed bool
	}{
		{
			name:    core.ResourceCPU,
			allowed: true,
		},
		{
			name:    core.ResourceMemory,
			allowed: true,
		},
		{
			name:    HugePageResourceName(resource.MustParse("2Mi")),
			allowed: false,
		},
	}
	for _, testCase := range testCases {
		if testCase.allowed != IsOvercommitAllowed(testCase.name) {
			t.Errorf("Unexpected result for %v", testCase.name)
		}
	}
}

func TestIsServiceIPSet(t *testing.T) {
	testCases := []struct {
		input  core.ServiceSpec
		output bool
		name   string
	}{
		{
			name: "nil cluster ip",
			input: core.ServiceSpec{
				ClusterIPs: nil,
			},

			output: false,
		},
		{
			name: "headless service",
			input: core.ServiceSpec{
				ClusterIP:  "None",
				ClusterIPs: []string{"None"},
			},
			output: false,
		},
		// true cases
		{
			name: "one ipv4",
			input: core.ServiceSpec{
				ClusterIP:  "1.2.3.4",
				ClusterIPs: []string{"1.2.3.4"},
			},
			output: true,
		},
		{
			name: "one ipv6",
			input: core.ServiceSpec{
				ClusterIP:  "2001::1",
				ClusterIPs: []string{"2001::1"},
			},
			output: true,
		},
		{
			name: "v4, v6",
			input: core.ServiceSpec{
				ClusterIP:  "1.2.3.4",
				ClusterIPs: []string{"1.2.3.4", "2001::1"},
			},
			output: true,
		},
		{
			name: "v6, v4",
			input: core.ServiceSpec{
				ClusterIP:  "2001::1",
				ClusterIPs: []string{"2001::1", "1.2.3.4"},
			},

			output: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			s := core.Service{
				Spec: tc.input,
			}
			if IsServiceIPSet(&s) != tc.output {
				t.Errorf("case, input: %v, expected: %v, got: %v", tc.input, tc.output, !tc.output)
			}
		})
	}
}

func TestHasInvalidLabelValueInNodeSelectorTerms(t *testing.T) {
	testCases := []struct {
		name   string
		terms  []core.NodeSelectorTerm
		expect bool
	}{
		{
			name: "valid values",
			terms: []core.NodeSelectorTerm{{
				MatchExpressions: []core.NodeSelectorRequirement{{
					Key:      "foo",
					Operator: core.NodeSelectorOpIn,
					Values:   []string{"far"},
				}},
			}},
			expect: false,
		},
		{
			name:   "empty terms",
			terms:  []core.NodeSelectorTerm{},
			expect: false,
		},
		{
			name: "invalid label value",
			terms: []core.NodeSelectorTerm{{
				MatchExpressions: []core.NodeSelectorRequirement{{
					Key:      "foo",
					Operator: core.NodeSelectorOpIn,
					Values:   []string{"-1"},
				}},
			}},
			expect: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := HasInvalidLabelValueInNodeSelectorTerms(tc.terms)
			if got != tc.expect {
				t.Errorf("exepct %v, got %v", tc.expect, got)
			}
		})
	}
}

func TestIsExtendedResourceName(t *testing.T) {
	prefix244 := strings.Repeat("a.", 121) + "aa"
	prefix245 := strings.Repeat("a.", 122) + "a"
	prefix253 := strings.Repeat("a.", 126) + "a"

	testCases := []struct {
		name         string
		resourceName core.ResourceName
		want         bool
	}{
		{name: "valid extended resource", resourceName: "example.com/foo", want: true},
		{name: "valid minimal extended resource", resourceName: "a/b", want: true},
		{name: "valid mixed case name with symbols", resourceName: "sub.example.com/My_Resource-1.0", want: true},
		{name: "valid max prefix length for quota", resourceName: core.ResourceName(prefix244 + "/gpu"), want: true},
		{name: "valid max name length", resourceName: core.ResourceName("example.com/" + strings.Repeat("a", 63)), want: true},
		{name: "valid requests domain without dot", resourceName: "requests/foo", want: true},
		{name: "valid prefix starting with requests without dot", resourceName: "requestsx.example.com/foo", want: true},
		{name: "valid name starting with requests.", resourceName: "example.com/requests.foo", want: true},
		{name: "empty", resourceName: "", want: false},
		{name: "native unprefixed cpu", resourceName: core.ResourceCPU, want: false},
		{name: "native hugepages", resourceName: core.ResourceHugePagesPrefix + "2Mi", want: false},
		{name: "native kubernetes.io prefix", resourceName: "kubernetes.io/foo", want: false},
		{name: "native subdomain kubernetes.io prefix", resourceName: "subdomain.kubernetes.io/foo", want: false},
		{name: "contains kubernetes.io/ substring", resourceName: "notkubernetes.io/foo", want: false},
		{name: "requests prefix", resourceName: "requests.example.com/foo", want: false},
		{name: "empty prefix", resourceName: "/foo", want: false},
		{name: "empty name", resourceName: "example.com/", want: false},
		{name: "multiple slashes", resourceName: "example.com/a/b", want: false},
		{name: "leading dot in prefix", resourceName: ".example.com/foo", want: false},
		{name: "trailing dot in prefix", resourceName: "example.com./foo", want: false},
		{name: "leading dash in prefix", resourceName: "-example.com/foo", want: false},
		{name: "uppercase in prefix", resourceName: "Example.com/foo", want: false},
		{name: "leading dash in name", resourceName: "example.com/-foo", want: false},
		{name: "name exceeds max length", resourceName: core.ResourceName("example.com/" + strings.Repeat("a", 64)), want: false},
		{name: "prefix exceeds max length for quota by 1", resourceName: core.ResourceName(prefix245 + "/gpu"), want: false},
		{name: "prefix at dns1123 max exceeds quota max", resourceName: core.ResourceName(prefix253 + "/gpu"), want: false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsExtendedResourceName(tc.resourceName); got != tc.want {
				t.Errorf("IsExtendedResourceName(%q) = %v, want %v", tc.resourceName, got, tc.want)
			}
		})
	}
}
