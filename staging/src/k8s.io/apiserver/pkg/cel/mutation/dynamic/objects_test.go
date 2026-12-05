/*
Copyright 2024 The Kubernetes Authors.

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

package dynamic

import (
	"reflect"
	"strings"
	"testing"

	"cel.dev/cel-go/common/types"
	"cel.dev/cel-go/common/types/ref"
)

func TestOptional(t *testing.T) {
	for _, tc := range []struct {
		name     string
		fields   map[string]ref.Val
		expected map[string]any
	}{
		{
			name: "present",
			fields: map[string]ref.Val{
				"zero": types.OptionalOf(types.IntZero),
			},
			expected: map[string]any{
				"zero": int64(0),
			},
		},
		{
			name: "none",
			fields: map[string]ref.Val{
				"absent": types.OptionalNone,
			},
			expected: map[string]any{
				// right now no way to differ from a plain null.
				// we will need to filter out optional.none() before this conversion.
				"absent": nil,
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := &ObjectVal{
				objectType: nil, // safe in this test, otherwise put a mock
				fields:     tc.fields,
			}
			converted := v.Value()
			if !reflect.DeepEqual(tc.expected, converted) {
				t.Errorf("wrong result, expected %v but got %v", tc.expected, converted)
			}
		})
	}
}

func TestCheckTypeNamesMatchFieldPathNames(t *testing.T) {
	for _, tc := range []struct {
		name        string
		obj         *ObjectVal
		expectError string
	}{
		{
			name: "valid",
			obj: &ObjectVal{
				objectType: types.NewObjectType("Object"),
				fields: map[string]ref.Val{
					"spec": &ObjectVal{
						objectType: types.NewObjectType("Object.spec"),
						fields: map[string]ref.Val{
							"replicas": types.Int(100),
							"m": types.NewRefValMap(nil, map[ref.Val]ref.Val{
								types.String("k1"): &ObjectVal{
									objectType: types.NewObjectType("Object.spec.m"),
								},
							}),
							"l": types.NewRefValList(nil, []ref.Val{
								&ObjectVal{
									objectType: types.NewObjectType("Object.spec.l"),
								},
							}),
						},
					},
				},
			},
		},
		{
			name: "invalid struct field",
			obj: &ObjectVal{
				objectType: types.NewObjectType("Object"),
				fields: map[string]ref.Val{"invalid": &ObjectVal{
					objectType: types.NewObjectType("Object.spec"),
					fields:     map[string]ref.Val{"replicas": types.Int(100)},
				}},
			},
			expectError: "unexpected type name \"Object.spec\", expected \"Object.invalid\"",
		},
		{
			name: "invalid map field",
			obj: &ObjectVal{
				objectType: types.NewObjectType("Object"),
				fields: map[string]ref.Val{
					"spec": &ObjectVal{
						objectType: types.NewObjectType("Object.spec"),
						fields: map[string]ref.Val{
							"replicas": types.Int(100),
							"m": types.NewRefValMap(nil, map[ref.Val]ref.Val{
								types.String("k1"): &ObjectVal{
									objectType: types.NewObjectType("Object.spec.invalid"),
								},
							}),
						},
					},
				},
			},
			expectError: "unexpected type name \"Object.spec.invalid\", expected \"Object.spec.m\"",
		},
		{
			name: "invalid list field",
			obj: &ObjectVal{
				objectType: types.NewObjectType("Object"),
				fields: map[string]ref.Val{
					"spec": &ObjectVal{
						objectType: types.NewObjectType("Object.spec"),
						fields: map[string]ref.Val{
							"replicas": types.Int(100),
							"l": types.NewRefValList(nil, []ref.Val{
								&ObjectVal{
									objectType: types.NewObjectType("Object.spec.invalid"),
								},
							}),
						},
					},
				},
			},
			expectError: "unexpected type name \"Object.spec.invalid\", expected \"Object.spec.l\"",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.obj.CheckTypeNamesMatchFieldPathNames()
			if tc.expectError == "" {
				if err != nil {
					t.Errorf("unexpected error: %v", err)
				}
			} else {
				if err == nil {
					t.Errorf("expected error")
				}
				if !strings.Contains(err.Error(), tc.expectError) {
					t.Errorf("expected error to contain %v, got %v", tc.expectError, err)
				}
			}
		})
	}
}

func TestConvertField(t *testing.T) {
	for _, tc := range []struct {
		name        string
		fields      map[string]ref.Val
		expected    map[string]any
		expectError string
	}{
		{
			name: "list of primitives and object",
			fields: map[string]ref.Val{
				"list": types.NewRefValList(nil, []ref.Val{
					types.String("hello"),
					&ObjectVal{
						objectType: types.NewObjectType("MyType"),
						fields: map[string]ref.Val{
							"foo": types.String("bar"),
						},
					},
				}),
			},
			expected: map[string]any{
				"list": []any{
					"hello",
					map[string]any{"foo": "bar"},
				},
			},
		},
		{
			name: "list of primitives and object (traits.Lister)",
			fields: map[string]ref.Val{
				"list": types.NewRefValList(types.DefaultTypeAdapter, []ref.Val{
					types.String("hello"),
					&ObjectVal{
						objectType: types.NewObjectType("MyType"),
						fields: map[string]ref.Val{
							"foo": types.String("bar"),
						},
					},
				}),
			},
			expected: map[string]any{
				"list": []any{
					"hello",
					map[string]any{"foo": "bar"},
				},
			},
		},
		{
			name: "map of primitives and object",
			fields: map[string]ref.Val{
				"map": types.NewRefValMap(nil, map[ref.Val]ref.Val{
					types.String("key1"): types.Int(42),
					types.String("key2"): &ObjectVal{
						objectType: types.NewObjectType("MyType"),
						fields: map[string]ref.Val{
							"foo": types.String("bar"),
						},
					},
				}),
			},
			expected: map[string]any{
				"map": map[string]any{
					"key1": int64(42),
					"key2": map[string]any{"foo": "bar"},
				},
			},
		},
		{
			name: "map of primitives and object (traits.Mapper)",
			fields: map[string]ref.Val{
				"map": types.NewRefValMap(types.DefaultTypeAdapter, map[ref.Val]ref.Val{
					types.String("key1"): types.Int(42),
					types.String("key2"): &ObjectVal{
						objectType: types.NewObjectType("MyType"),
						fields: map[string]ref.Val{
							"foo": types.String("bar"),
						},
					},
				}),
			},
			expected: map[string]any{
				"map": map[string]any{
					"key1": int64(42),
					"key2": map[string]any{"foo": "bar"},
				},
			},
		},
		{
			name: "map literal inside list",
			fields: map[string]ref.Val{
				"list": types.NewRefValList(nil, []ref.Val{
					types.NewRefValMap(nil, map[ref.Val]ref.Val{
						types.String("name"): types.String("my-secret"),
					}),
				}),
			},
			expected: map[string]any{
				"list": []any{
					map[string]any{"name": "my-secret"},
				},
			},
		},
		{
			name: "list inside list",
			fields: map[string]ref.Val{
				"list": types.NewRefValList(nil, []ref.Val{
					types.NewRefValList(nil, []ref.Val{types.String("a")}),
				}),
			},
			expected: map[string]any{
				"list": []any{
					[]any{"a"},
				},
			},
		},
		{
			name: "list of map literals inside map",
			fields: map[string]ref.Val{
				"map": types.NewRefValMap(nil, map[ref.Val]ref.Val{
					types.String("key"): types.NewRefValList(nil, []ref.Val{
						types.NewRefValMap(nil, map[ref.Val]ref.Val{
							types.String("a"): types.String("b"),
						}),
					}),
				}),
			},
			expected: map[string]any{
				"map": map[string]any{
					"key": []any{
						map[string]any{"a": "b"},
					},
				},
			},
		},
		{
			name: "map inside map",
			fields: map[string]ref.Val{
				"map": types.NewRefValMap(nil, map[ref.Val]ref.Val{
					types.String("a"): types.NewRefValMap(nil, map[ref.Val]ref.Val{
						types.String("b"): types.String("c"),
					}),
				}),
			},
			expected: map[string]any{
				"map": map[string]any{
					"a": map[string]any{"b": "c"},
				},
			},
		},
		{
			name: "invalid map key type inside list",
			fields: map[string]ref.Val{
				"list": types.NewRefValList(nil, []ref.Val{
					types.NewRefValMap(nil, map[ref.Val]ref.Val{
						types.Int(100): types.String("value"),
					}),
				}),
			},
			expectError: "not string",
		},
		{
			name: "invalid map key type",
			fields: map[string]ref.Val{
				"badMap": types.NewRefValMap(nil, map[ref.Val]ref.Val{
					types.Int(100): types.String("value"),
				}),
			},
			expectError: "not string",
		},
		{
			name: "invalid nested object map key type",
			fields: map[string]ref.Val{
				"nested": &ObjectVal{
					objectType: types.NewObjectType("Root.nested"),
					fields: map[string]ref.Val{
						"badMap": types.NewRefValMap(nil, map[ref.Val]ref.Val{
							types.Int(100): types.String("value"),
						}),
					},
				},
			},
			expectError: "not string",
		},
		{
			name: "invalid list element error",
			fields: map[string]ref.Val{
				"badList": types.DefaultTypeAdapter.NativeToValue([]any{
					map[int]string{200: "value"},
				}),
			},
			expectError: "not string",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := &ObjectVal{
				objectType: types.NewObjectType("Root"),
				fields:     tc.fields,
			}
			converted, err := v.ConvertToNative(reflect.TypeFor[map[string]any]())
			if tc.expectError != "" {
				if err == nil {
					t.Fatalf("expected error containing %q, got nil", tc.expectError)
				}
				if !strings.Contains(err.Error(), tc.expectError) {
					t.Errorf("expected error containing %q, got %v", tc.expectError, err)
				}
			} else {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				if !reflect.DeepEqual(tc.expected, converted) {
					t.Errorf("wrong result\nexpected: %#v\ngot:      %#v", tc.expected, converted)
				}
			}
		})
	}
}

type countingVal struct {
	ref.Val
	valueCalls int
}

func (c *countingVal) Value() any {
	c.valueCalls++
	return c.Val.Value()
}

func TestConvertFieldSingleEvaluation(t *testing.T) {
	leaf := &countingVal{Val: types.String("nginx")}
	obj := &ObjectVal{fields: map[string]ref.Val{"name": leaf}}
	for range 4 {
		obj = &ObjectVal{fields: map[string]ref.Val{"nested": obj}}
	}

	if _, err := obj.ConvertToNative(reflect.TypeFor[map[string]any]()); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if leaf.valueCalls != 1 {
		t.Errorf("expected leaf.Value() to be called once, got %d calls", leaf.valueCalls)
	}
}

func BenchmarkConvertToNative(b *testing.B) {
	obj := &ObjectVal{
		fields: map[string]ref.Val{
			"name":  types.String("nginx"),
			"image": types.String("nginx:latest"),
			"labels": types.NewRefValMap(nil, map[ref.Val]ref.Val{
				types.String("app"): types.String("nginx"),
			}),
			"args": types.NewRefValList(nil, []ref.Val{
				types.String("--port=8080"),
			}),
		},
	}
	for range 4 {
		obj = &ObjectVal{fields: map[string]ref.Val{"nested": obj}}
	}

	targetType := reflect.TypeFor[map[string]any]()
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := obj.ConvertToNative(targetType); err != nil {
			b.Fatal(err)
		}
	}
}
