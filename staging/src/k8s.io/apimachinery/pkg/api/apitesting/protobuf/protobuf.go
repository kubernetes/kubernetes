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
	"fmt"
	"reflect"
	"sort"
	"strings"

	"k8s.io/apimachinery/pkg/runtime"
)

// VerifyStructTagWireTypes checks that the wire type in every `protobuf:"..."`
// struct tag of the types registered in scheme, and of every type reachable
// from their fields, matches the Go type of the field.
//
// The generated marshallers do not read these tags, so a wrong wire type does
// not change the wire format, but libraries that derive protobuf descriptors
// from struct tags at runtime (for example google.golang.org/protobuf's legacy
// message support) trust the tag and fail when it disagrees with the Go type.
func VerifyStructTagWireTypes(scheme *runtime.Scheme) []error {
	var types []reflect.Type
	for _, t := range scheme.AllKnownTypes() {
		types = append(types, t)
	}
	return verifyStructTagWireTypes(types...)
}

func verifyStructTagWireTypes(types ...reflect.Type) []error {
	// Visit types in a stable order so that errors are reported deterministically.
	sort.Slice(types, func(i, j int) bool {
		return typeName(types[i]) < typeName(types[j])
	})

	visited := map[reflect.Type]bool{}
	var errs []error
	var visit func(t reflect.Type)
	visit = func(t reflect.Type) {
		for t.Kind() == reflect.Pointer || t.Kind() == reflect.Slice || t.Kind() == reflect.Array || t.Kind() == reflect.Map {
			t = t.Elem()
		}
		if t.Kind() != reflect.Struct || visited[t] {
			return
		}
		visited[t] = true
		for f := range t.Fields() {
			visit(f.Type)
			tag, ok := f.Tag.Lookup("protobuf")
			if !ok || tag == "-" {
				continue
			}
			got, _, _ := strings.Cut(tag, ",")
			want, err := expectedWireType(f.Type)
			if err != nil {
				errs = append(errs, fmt.Errorf("%s.%s: %w", typeName(t), f.Name, err))
				continue
			}
			if got != want {
				errs = append(errs, fmt.Errorf("%s.%s: Go type %s needs protobuf wire type %s, tag says %s", typeName(t), f.Name, f.Type, want, got))
			}
		}
	}
	for _, t := range types {
		visit(t)
	}
	return errs
}

// expectedWireType returns the wire type word that a protobuf struct tag must
// carry for a field of the given Go type.
func expectedWireType(t reflect.Type) (string, error) {
	switch t.Kind() {
	case reflect.Pointer:
		return expectedWireType(t.Elem())
	case reflect.Slice:
		if t.Elem().Kind() == reflect.Uint8 {
			return "bytes", nil
		}
		return expectedWireType(t.Elem())
	case reflect.Map, reflect.Struct, reflect.Interface, reflect.String:
		return "bytes", nil
	case reflect.Bool, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return "varint", nil
	case reflect.Float64:
		return "fixed64", nil
	case reflect.Float32:
		return "fixed32", nil
	default:
		return "", fmt.Errorf("unhandled Go type %s (kind %s) for protobuf struct tag", t, t.Kind())
	}
}

func typeName(t reflect.Type) string {
	return t.PkgPath() + "." + t.Name()
}
