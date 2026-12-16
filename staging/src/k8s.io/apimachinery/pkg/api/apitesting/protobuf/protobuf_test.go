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

package protobuf

import (
	"reflect"
	"testing"
)

type valid struct {
	String   string            `protobuf:"bytes,1,opt,name=string"`
	Bytes    []byte            `protobuf:"bytes,2,opt,name=bytes"`
	Bool     *bool             `protobuf:"varint,3,opt,name=bool"`
	Int32    int32             `protobuf:"varint,4,opt,name=int32"`
	Int64s   []int64           `protobuf:"varint,5,rep,name=int64s"`
	Float64  float64           `protobuf:"fixed64,6,opt,name=float64"`
	Map      map[string]string `protobuf:"bytes,7,rep,name=map"`
	Nested   []nested          `protobuf:"bytes,8,rep,name=nested"`
	Untagged int32
	Skipped  int32 `protobuf:"-"`
}

type nested struct {
	Value string `protobuf:"bytes,1,opt,name=value"`
}

type wrongScalar struct {
	Count *int32 `protobuf:"bytes,1,opt,name=count"`
}

type wrongNested struct {
	Items map[string]wrongNestedItem `protobuf:"bytes,1,rep,name=items"`
}

type wrongNestedItem struct {
	Enabled bool `protobuf:"bytes,1,opt,name=enabled"`
}

type unhandledKind struct {
	Ch chan int `protobuf:"bytes,1,opt,name=ch"`
}

func TestVerifyStructTagWireTypes(t *testing.T) {
	pkg := reflect.TypeFor[valid]().PkgPath()
	tests := []struct {
		name string
		typ  reflect.Type
		want []string
	}{
		{
			name: "valid",
			typ:  reflect.TypeFor[valid](),
		},
		{
			name: "wrong scalar wire type",
			typ:  reflect.TypeFor[wrongScalar](),
			want: []string{pkg + ".wrongScalar.Count: Go type *int32 needs protobuf wire type varint, tag says bytes"},
		},
		{
			name: "wrong wire type in nested type",
			typ:  reflect.TypeFor[wrongNested](),
			want: []string{pkg + ".wrongNestedItem.Enabled: Go type bool needs protobuf wire type varint, tag says bytes"},
		},
		{
			name: "unhandled kind",
			typ:  reflect.TypeFor[unhandledKind](),
			want: []string{pkg + ".unhandledKind.Ch: unhandled Go type chan int (kind chan) for protobuf struct tag"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got []string
			for _, err := range verifyStructTagWireTypes(tt.typ) {
				got = append(got, err.Error())
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got errors %q, want %q", got, tt.want)
			}
		})
	}
}
