/*
Copyright 2017 The Kubernetes Authors.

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

package validation

import (
	"strings"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/kubernetes/pkg/apis/core"
	"k8s.io/kubernetes/pkg/apis/scheduling"
	schedulingapiv1 "k8s.io/kubernetes/pkg/apis/scheduling/v1"
)

func TestValidatePriorityClass(t *testing.T) {
	spcs := schedulingapiv1.SystemPriorityClasses()
	successCases := map[string]scheduling.PriorityClass{
		"no description": {
			ObjectMeta: metav1.ObjectMeta{Name: "tier1", Namespace: ""},
			Value:      100,
		},
		"with description": {
			ObjectMeta:    metav1.ObjectMeta{Name: "tier1", Namespace: ""},
			Value:         200,
			GlobalDefault: false,
			Description:   "Used for the highest priority pods.",
		},
		"system node critical": {
			ObjectMeta:    metav1.ObjectMeta{Name: spcs[0].Name, Namespace: ""},
			Value:         spcs[0].Value,
			GlobalDefault: spcs[0].GlobalDefault,
			Description:   "system priority class 0",
		},
	}

	for k, v := range successCases {
		if errs := ValidatePriorityClass(&v); len(errs) != 0 {
			t.Errorf("Expected success for %s, got %v", k, errs)
		}
	}

	errorCases := map[string]scheduling.PriorityClass{
		"with namespace": {
			ObjectMeta: metav1.ObjectMeta{Name: "tier1", Namespace: "foo"},
			Value:      100,
		},
		"invalid name": {
			ObjectMeta: metav1.ObjectMeta{Name: "tier&1", Namespace: ""},
			Value:      100,
		},
		"incorrect system class name": {
			ObjectMeta:    metav1.ObjectMeta{Name: spcs[0].Name, Namespace: ""},
			Value:         0,
			GlobalDefault: spcs[0].GlobalDefault,
		},
		"incorrect system class value": {
			ObjectMeta:    metav1.ObjectMeta{Name: "system-something", Namespace: ""},
			Value:         spcs[0].Value,
			GlobalDefault: spcs[0].GlobalDefault,
		},
		"empty preemptionPolicy": {
			ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: ""},
			Value:            100,
			PreemptionPolicy: new(core.PreemptionPolicy("")),
		},
		"unknown preemptionPolicy": {
			ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: ""},
			Value:            100,
			PreemptionPolicy: new(core.PreemptionPolicy("Invalid")),
		},
	}

	for k, v := range errorCases {
		if errs := ValidatePriorityClass(&v); len(errs) == 0 {
			t.Errorf("Expected error for %s, but it succeeded", k)
		}
	}
}

func TestValidatePriorityClassUpdate(t *testing.T) {
	preemptLowerPriority := core.PreemptLowerPriority
	preemptNever := core.PreemptNever

	old := scheduling.PriorityClass{
		ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "", ResourceVersion: "1"},
		Value:            100,
		PreemptionPolicy: &preemptLowerPriority,
	}
	successCases := map[string]scheduling.PriorityClass{
		"no change": {
			ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "", ResourceVersion: "2"},
			Value:            100,
			PreemptionPolicy: &preemptLowerPriority,
			Description:      "Used for the highest priority pods.",
		},
		"change description": {
			ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "", ResourceVersion: "2"},
			Value:            100,
			PreemptionPolicy: &preemptLowerPriority,
			Description:      "A different description.",
		},
		"remove description": {
			ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "", ResourceVersion: "2"},
			Value:            100,
			PreemptionPolicy: &preemptLowerPriority,
		},
		"change globalDefault": {
			ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "", ResourceVersion: "2"},
			Value:            100,
			PreemptionPolicy: &preemptLowerPriority,
			GlobalDefault:    true,
		},
	}

	for k, v := range successCases {
		if errs := ValidatePriorityClassUpdate(&v, &old); len(errs) != 0 {
			t.Errorf("Expected success for %s, got %v", k, errs)
		}
	}

	errorCases := map[string]struct {
		P            scheduling.PriorityClass
		expectedErrs field.ErrorList
	}{
		"add namespace": {
			P: scheduling.PriorityClass{
				ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "foo", ResourceVersion: "2"},
				Value:            100,
				PreemptionPolicy: &preemptLowerPriority,
			},
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata.namespace"), nil, "field is immutable").WithOrigin("immutable"),
			},
		},
		"change name": {
			P: scheduling.PriorityClass{
				ObjectMeta:       metav1.ObjectMeta{Name: "tier2", Namespace: "", ResourceVersion: "2"},
				Value:            100,
				PreemptionPolicy: &preemptLowerPriority,
			},
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata.name"), nil, "field is immutable"),
			},
		},
		"remove value": {
			P: scheduling.PriorityClass{
				ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "", ResourceVersion: "2"},
				PreemptionPolicy: &preemptLowerPriority,
			},
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("value"), nil, "field is immutable").WithOrigin("immutable"),
			},
		},
		"change value": {
			P: scheduling.PriorityClass{
				ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "", ResourceVersion: "2"},
				Value:            101,
				PreemptionPolicy: &preemptLowerPriority,
			},
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("value"), nil, "field is immutable").WithOrigin("immutable"),
			},
		},
		"change preemptionPolicy": {
			P: scheduling.PriorityClass{
				ObjectMeta:       metav1.ObjectMeta{Name: "tier1", Namespace: "", ResourceVersion: "2"},
				Value:            100,
				PreemptionPolicy: &preemptNever,
			},
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("preemptionPolicy"), nil, "field is immutable"),
			},
		},
	}

	for k, v := range errorCases {
		errs := ValidatePriorityClassUpdate(&v.P, &old)
		if len(errs) == 0 {
			t.Errorf("Expected error for %s, but it succeeded", k)
			continue
		}
		matcher := field.ErrorMatcher{}.ByType().ByField().ByOrigin().ByDetailSubstring()
		matcher.Test(t, v.expectedErrs, errs)
	}
}

func TestValidateWorkload(t *testing.T) {
	successCases := map[string]*scheduling.Workload{
		"basic and gang policies": mkWorkload(),
		"no controllerRef": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.ControllerRef = nil
		}),
		"no pod group scheduling constraints": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.PodGroupTemplates[1].SchedulingConstraints = nil
		}),
		"no composite pod group scheduling constraints": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.CompositePodGroupTemplates[1].SchedulingConstraints = nil
		}),
		"composite pod group template with basic scheduling policy having direct and indirect children with basic scheduling policy": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
				Name: "nestedbasic",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Basic: &scheduling.CompositeBasicSchedulingPolicy{},
				},
				CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
					Name: "deepbasic",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Basic: &scheduling.CompositeBasicSchedulingPolicy{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "deepleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
					}},
				}},
				PodGroupTemplates: []scheduling.PodGroupTemplate{{
					Name: "nestedleaf",
					SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
						Basic: &scheduling.BasicSchedulingPolicy{},
					},
				}},
			}}
		}),
		"composite pod group template with basic scheduling policy having direct and indirect children with gang scheduling policy": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
				Gang: &scheduling.GangSchedulingPolicy{MinCount: 2},
			}
			w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
				Name: "nestedgang",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 2},
				},
				CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
					Name: "deepgang",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 2},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "deepleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 2},
						},
					}},
				}},
				PodGroupTemplates: []scheduling.PodGroupTemplate{{
					Name: "nestedleaf",
					SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
						Gang: &scheduling.GangSchedulingPolicy{MinCount: 2},
					},
				}},
			}}
		}),
		"composite pod group template with gang scheduling policy having direct and indirect children with gang scheduling policy": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
				Name: "nestedgang",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 2},
				},
				CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
					Name: "deepgang",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 2},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "deepleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 2},
						},
					}},
				}},
				PodGroupTemplates: []scheduling.PodGroupTemplate{{
					Name: "nestedleaf",
					SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
						Gang: &scheduling.GangSchedulingPolicy{MinCount: 2},
					},
				}},
			}}
		}),
		"composite pod group template with single disruption mode having direct and indirect children with single disruption mode": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.CompositePodGroupTemplates[0].DisruptionMode = &scheduling.CompositeDisruptionMode{
				Single: &scheduling.SingleCompositeDisruptionMode{},
			}
			w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
				Single: &scheduling.SingleDisruptionMode{},
			}
			w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
				Name: "nestedsingle",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Basic: &scheduling.CompositeBasicSchedulingPolicy{},
				},
				DisruptionMode: &scheduling.CompositeDisruptionMode{
					Single: &scheduling.SingleCompositeDisruptionMode{},
				},
				CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
					Name: "deepsingle",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Basic: &scheduling.CompositeBasicSchedulingPolicy{},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						Single: &scheduling.SingleCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "deepleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
						DisruptionMode: &scheduling.DisruptionMode{
							Single: &scheduling.SingleDisruptionMode{},
						},
					}},
				}},
				PodGroupTemplates: []scheduling.PodGroupTemplate{{
					Name: "nestedleaf",
					SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
						Basic: &scheduling.BasicSchedulingPolicy{},
					},
					DisruptionMode: &scheduling.DisruptionMode{
						Single: &scheduling.SingleDisruptionMode{},
					},
				}},
			}}
		}),
		"composite pod group template with single disruption mode having direct and indirect children with all disruption mode": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.CompositePodGroupTemplates[0].DisruptionMode = &scheduling.CompositeDisruptionMode{
				Single: &scheduling.SingleCompositeDisruptionMode{},
			}
			w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
				Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
			}
			w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
				All: &scheduling.AllDisruptionMode{},
			}
			w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
				Name: "nestedall",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
				},
				DisruptionMode: &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				},
				CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
					Name: "deepall",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						All: &scheduling.AllCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "deepleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
						DisruptionMode: &scheduling.DisruptionMode{
							All: &scheduling.AllDisruptionMode{},
						},
					}},
				}},
				PodGroupTemplates: []scheduling.PodGroupTemplate{{
					Name: "nestedleaf",
					SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
						Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
					},
					DisruptionMode: &scheduling.DisruptionMode{
						All: &scheduling.AllDisruptionMode{},
					},
				}},
			}}
		}),
		"composite pod group template with all disruption mode having direct and indirect children with all disruption mode": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
				All: &scheduling.AllCompositeDisruptionMode{},
			}
			w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
				All: &scheduling.AllDisruptionMode{},
			}
			w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
				Name: "nestedall",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
				},
				DisruptionMode: &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				},
				CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
					Name: "deepall",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						All: &scheduling.AllCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "deepleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
						DisruptionMode: &scheduling.DisruptionMode{
							All: &scheduling.AllDisruptionMode{},
						},
					}},
				}},
				PodGroupTemplates: []scheduling.PodGroupTemplate{{
					Name: "nestedleaf",
					SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
						Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
					},
					DisruptionMode: &scheduling.DisruptionMode{
						All: &scheduling.AllDisruptionMode{},
					},
				}},
			}}
		}),
		"all templates share matching preemptionPolicy": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
				Name: "nestedcpg",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Basic: &scheduling.CompositeBasicSchedulingPolicy{},
				},
				PreemptionPolicy: new(scheduling.PreemptNever),
				PodGroupTemplates: []scheduling.PodGroupTemplate{{
					Name: "nestedleaf",
					SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
						Basic: &scheduling.BasicSchedulingPolicy{},
					},
					PreemptionPolicy: new(scheduling.PreemptNever),
				}},
			}}
			for i := range w.Spec.PodGroupTemplates {
				w.Spec.PodGroupTemplates[i].PreemptionPolicy = new(scheduling.PreemptNever)
			}
			for i := range w.Spec.CompositePodGroupTemplates {
				w.Spec.CompositePodGroupTemplates[i].PreemptionPolicy = new(scheduling.PreemptNever)
				for j := range w.Spec.CompositePodGroupTemplates[i].PodGroupTemplates {
					w.Spec.CompositePodGroupTemplates[i].PodGroupTemplates[j].PreemptionPolicy = new(scheduling.PreemptNever)
				}
			}
		}),
		"max tree height": mkWorkload(func(w *scheduling.Workload) {
			w.Spec.PodGroupTemplates = nil
			w.Spec.CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{
				{ // depth 1
					Name: "cpg1",
					CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
						{ // depth 2
							Name: "cpg2",
							CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
								{ // depth 3
									Name: "cpg3",
									CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
										{ // depth 4
											Name: "cpg4", PodGroupTemplates: []scheduling.PodGroupTemplate{{Name: "leaf"}},
										},
									},
								},
							},
						},
					},
				},
			}
		}),
	}
	for name, workload := range successCases {
		errs := ValidateWorkload(workload)
		if len(errs) != 0 {
			t.Errorf("Expected success for %q: %v", name, errs)
		}
	}

	failureCases := map[string]struct {
		workload     *scheduling.Workload
		expectedErrs field.ErrorList
	}{
		"composite pod group template has no children": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates = nil
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(0), "main", "must have at least one child PodGroupTemplate or CompositePodGroupTemplate"),
			},
		},
		"composite pod group template nested child has no children": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates = nil
				w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{
					{
						Name: "sub",
						SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
							Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
						},
					},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(0).Child("compositePodGroupTemplates").Index(0), "sub", "must have at least one child PodGroupTemplate or CompositePodGroupTemplate"),
			},
		},
		"composite pod group template with gang policy having a direct child pod group template with basic policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
					Basic: &scheduling.BasicSchedulingPolicy{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with gang policy having a direct child composite pod group template with basic policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedbasic",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Basic: &scheduling.CompositeBasicSchedulingPolicy{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with gang policy having an indirect child pod group template with basic policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedgang",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 2},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedbasicleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("podGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with gang policy having an indirect child composite pod group template with basic policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedgang",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 2},
					},
					CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
						Name: "deepbasic",
						SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
							Basic: &scheduling.CompositeBasicSchedulingPolicy{},
						},
						PodGroupTemplates: []scheduling.PodGroupTemplate{{
							Name: "deepleaf",
							SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
								Basic: &scheduling.BasicSchedulingPolicy{},
							},
						}},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("compositePodGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with gang policy having both child composite pod group template and child pod group template with basic policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
					Basic: &scheduling.BasicSchedulingPolicy{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedbasic",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Basic: &scheduling.CompositeBasicSchedulingPolicy{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with both basic and gang policy having a direct child pod group template with basic policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].SchedulingPolicy.Basic = &scheduling.CompositeBasicSchedulingPolicy{}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
					Basic: &scheduling.BasicSchedulingPolicy{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with gang policy having a direct child pod group template with empty policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with both basic and gang policy having a direct child composite pod group template with basic policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].SchedulingPolicy.Basic = &scheduling.CompositeBasicSchedulingPolicy{}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedbasic",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Basic: &scheduling.CompositeBasicSchedulingPolicy{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with gang policy having a direct child composite pod group template with empty policy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name:             "nestedempty",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
			},
		},
		"composite pod group template with all disruption mode having a direct child pod group template with single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					Single: &scheduling.SingleDisruptionMode{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having a direct child pod group template with unset disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = nil
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with both single and all disruption mode having a direct child pod group template with single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					Single: &scheduling.SingleCompositeDisruptionMode{},
					All:    &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					Single: &scheduling.SingleDisruptionMode{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having a direct child pod group template with empty disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with both single and all disruption mode having a direct child composite pod group template with single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					Single: &scheduling.SingleCompositeDisruptionMode{},
					All:    &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedsingle",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						Single: &scheduling.SingleCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having a direct child composite pod group template with empty disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedempty",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having a direct child composite pod group template with single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedsingle",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						Single: &scheduling.SingleCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having a direct child composite pod group template with unset disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedunset",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: nil,
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having an indirect child pod group template with single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedall",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						All: &scheduling.AllCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedsingleleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
						DisruptionMode: &scheduling.DisruptionMode{
							Single: &scheduling.SingleDisruptionMode{},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having an indirect child pod group template with unset disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedall",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						All: &scheduling.AllCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedunsetleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
						DisruptionMode: nil,
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having an indirect child composite pod group template with single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedall",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						All: &scheduling.AllCompositeDisruptionMode{},
					},
					CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
						Name: "deepsingle",
						SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
							Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
						},
						DisruptionMode: &scheduling.CompositeDisruptionMode{
							Single: &scheduling.SingleCompositeDisruptionMode{},
						},
						PodGroupTemplates: []scheduling.PodGroupTemplate{{
							Name: "deepleaf",
							SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
								Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
							},
						}},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having an indirect child composite pod group template with unset disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedall",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						All: &scheduling.AllCompositeDisruptionMode{},
					},
					CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
						Name: "deepunset",
						SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
							Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
						},
						DisruptionMode: nil,
						PodGroupTemplates: []scheduling.PodGroupTemplate{{
							Name: "deepleaf",
							SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
								Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
							},
						}},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with all disruption mode having both child composite pod group template and child pod group template with single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					Single: &scheduling.SingleDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedsingle",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Gang: &scheduling.CompositeGangSchedulingPolicy{MinGroupCount: 1},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						Single: &scheduling.SingleCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"pod group template with basic policy and all disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "podGroupTemplates").Index(0).Child("disruptionMode"), nil, `cannot have "all" disruption mode when scheduling policy is other than "gang"`),
			},
		},
		"composite pod group template with basic policy and all disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[0].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
					Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
				}
				w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `cannot have "all" disruption mode when scheduling policy is other than "gang"`),
			},
		},
		"nested composite pod group template with basic policy and all disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedbasicall",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Basic: &scheduling.CompositeBasicSchedulingPolicy{},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						All: &scheduling.AllCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{MinCount: 1},
						},
						DisruptionMode: &scheduling.DisruptionMode{
							All: &scheduling.AllDisruptionMode{},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(0).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `cannot have "all" disruption mode when scheduling policy is other than "gang"`),
			},
		},
		"nested pod group template with basic policy and all disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(0).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `cannot have "all" disruption mode when scheduling policy is other than "gang"`),
			},
		},
		"composite pod group template with gang policy and all disruption mode having a direct child pod group template with basic policy and single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
					Basic: &scheduling.BasicSchedulingPolicy{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					Single: &scheduling.SingleDisruptionMode{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("podGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"composite pod group template with gang policy and all disruption mode having a direct child composite pod group template with basic policy and single disruption mode": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates[1].DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
				w.Spec.CompositePodGroupTemplates[1].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedbasicsingle",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Basic: &scheduling.CompositeBasicSchedulingPolicy{},
					},
					DisruptionMode: &scheduling.CompositeDisruptionMode{
						Single: &scheduling.SingleCompositeDisruptionMode{},
					},
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("schedulingPolicy"), nil, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`),
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(1).Child("compositePodGroupTemplates").Index(0).Child("disruptionMode"), nil, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`),
			},
		},
		"no name": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Name = ""
			}),
			expectedErrs: field.ErrorList{
				field.Required(field.NewPath("metadata", "name"), "name or generateName is required"),
			},
		},
		"invalid name": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Name = ".workload"
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "name"), ".workload", "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"too long name": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Name = strings.Repeat("w", 254)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "name"), ".name", "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"duplicate names deep in tree": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates = nil
				w.Spec.CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{
					{
						Name: "main",
						CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
							{Name: "main", PodGroupTemplates: []scheduling.PodGroupTemplate{{Name: "leaf"}}},
						},
					},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Duplicate(field.NewPath("spec", "compositePodGroupTemplates").Index(0).Child("compositePodGroupTemplates").Index(0).Child("name"), "main"),
			},
		},
		"duplicate names in tree": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates = nil
				w.Spec.CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{
					{
						Name: "cpg1",
						CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
							{
								Name: "cpg2",
								PodGroupTemplates: []scheduling.PodGroupTemplate{
									{Name: "group1"},
								},
							},
						},
						PodGroupTemplates: []scheduling.PodGroupTemplate{
							{Name: "group1"},
						},
					},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Duplicate(field.NewPath("spec", "compositePodGroupTemplates").Index(0).Child("compositePodGroupTemplates").Index(0).Child("podGroupTemplates").Index(0).Child("name"), "group1"),
			},
		},
		"exceeds max tree height": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates = nil
				w.Spec.CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{
					{ // depth 1
						Name: "cpg1",
						CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
							{ // depth 2
								Name: "cpg2",
								CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
									{ // depth 3
										Name: "cpg3",
										CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
											{ // depth 4
												Name: "cpg4",
												CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{
													{ // depth 5
														Name: "cpg5", PodGroupTemplates: []scheduling.PodGroupTemplate{{Name: "leaf"}},
													},
												},
											},
										},
									},
								},
							},
						},
					},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "compositePodGroupTemplates").Index(0), nil, "maximum template hierarchy depth is 5"),
			},
		},
		"no namespace": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Namespace = ""
			}),
			expectedErrs: field.ErrorList{
				field.Required(field.NewPath("metadata", "namespace"), "Required value"),
			},
		},
		"invalid namespace": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Namespace = ".ns"
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "namespace"), ".ns", "a DNS-1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"too long namespace": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Namespace = strings.Repeat("n", 64)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "namespace"), strings.Repeat("n", 64), "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"pod group templates with mismatched preemptionPolicy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates = nil
				w.Spec.PodGroupTemplates[0].PreemptionPolicy = new(scheduling.PreemptLowerPriority)
				w.Spec.PodGroupTemplates[1].PreemptionPolicy = new(scheduling.PreemptNever)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec"), nil, "all priority, priorityClassName, and preemptionPolicy values must be identical, detected multiple values"),
			},
		},
		"pod group templates with unset and set preemptionPolicy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.CompositePodGroupTemplates = nil
				w.Spec.PodGroupTemplates[0].PreemptionPolicy = nil
				w.Spec.PodGroupTemplates[1].PreemptionPolicy = new(scheduling.PreemptNever)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec"), nil, "all priority, priorityClassName, and preemptionPolicy values must be identical, detected multiple values"),
			},
		},
		"composite pod group hierarchy with mismatched preemptionPolicy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates = nil
				w.Spec.CompositePodGroupTemplates = w.Spec.CompositePodGroupTemplates[:1]
				w.Spec.CompositePodGroupTemplates[0].PreemptionPolicy = new(scheduling.PreemptLowerPriority)
				w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].PreemptionPolicy = new(scheduling.PreemptNever)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec"), nil, "all priority, priorityClassName, and preemptionPolicy values must be identical, detected multiple values"),
			},
		},
		"composite pod group hierarchy with child composite pod group template having mismatched preemptionPolicy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates = nil
				w.Spec.CompositePodGroupTemplates = w.Spec.CompositePodGroupTemplates[:1]
				w.Spec.CompositePodGroupTemplates[0].PreemptionPolicy = new(scheduling.PreemptLowerPriority)
				w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].PreemptionPolicy = new(scheduling.PreemptLowerPriority)
				w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
					Name: "nestedcpg",
					SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
						Basic: &scheduling.CompositeBasicSchedulingPolicy{},
					},
					PreemptionPolicy: new(scheduling.PreemptNever),
					PodGroupTemplates: []scheduling.PodGroupTemplate{{
						Name: "nestedleaf",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
						PreemptionPolicy: new(scheduling.PreemptLowerPriority),
					}},
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec"), nil, "all priority, priorityClassName, and preemptionPolicy values must be identical, detected multiple values"),
			},
		},
		"composite pod group hierarchy with unset and set preemptionPolicy": {
			workload: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates = nil
				w.Spec.CompositePodGroupTemplates = w.Spec.CompositePodGroupTemplates[:1]
				w.Spec.CompositePodGroupTemplates[0].PreemptionPolicy = nil
				// Unset is resolved from the PriorityClass, so it doesn't equal PreemptLowerPriority.
				w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].PreemptionPolicy = new(scheduling.PreemptLowerPriority)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec"), nil, "all priority, priorityClassName, and preemptionPolicy values must be identical, detected multiple values"),
			},
		},
	}

	for name, tc := range failureCases {
		t.Run(name, func(t *testing.T) {
			errs := ValidateWorkload(tc.workload)
			if len(errs) == 0 {
				t.Errorf("Expected failure")
				return
			}
			if len(errs) != len(tc.expectedErrs) {
				t.Errorf("Expected %d errors, got %d: %v", len(tc.expectedErrs), len(errs), errs)
				return
			}
			matcher := field.ErrorMatcher{}.ByType().ByField()
			matcher.Test(t, tc.expectedErrs, errs)
		})
	}
}

func TestValidateWorkloadUpdate(t *testing.T) {
	withBasicAndAllDisruptionMode := func(w *scheduling.Workload) {
		w.Spec.PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
			All: &scheduling.AllDisruptionMode{},
		}
		w.Spec.CompositePodGroupTemplates[0].DisruptionMode = &scheduling.CompositeDisruptionMode{
			All: &scheduling.AllCompositeDisruptionMode{},
		}
		w.Spec.CompositePodGroupTemplates[0].PodGroupTemplates[0].DisruptionMode = &scheduling.DisruptionMode{
			All: &scheduling.AllDisruptionMode{},
		}
	}
	withNestedCPGBasicAndAllDisruptionMode := func(w *scheduling.Workload) {
		w.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates = []scheduling.CompositePodGroupTemplate{{
			Name: "nestedcpg",
			SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
				Basic: &scheduling.CompositeBasicSchedulingPolicy{},
			},
			DisruptionMode: &scheduling.CompositeDisruptionMode{
				All: &scheduling.AllCompositeDisruptionMode{},
			},
			PodGroupTemplates: []scheduling.PodGroupTemplate{{
				Name: "nestedpg",
				SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
					Basic: &scheduling.BasicSchedulingPolicy{},
				},
				DisruptionMode: &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				},
			}},
		}}
	}
	withLabel := func(w *scheduling.Workload) {
		w.Labels = map[string]string{"foo": "bar"}
	}
	successCases := map[string]struct {
		old    *scheduling.Workload
		update *scheduling.Workload
	}{
		"no change": {
			old:    mkWorkload(),
			update: mkWorkload(),
		},
		"stored templates with mismatched preemptionPolicy": {
			old: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates[0].PreemptionPolicy = new(scheduling.PreemptLowerPriority)
				w.Spec.PodGroupTemplates[1].PreemptionPolicy = new(scheduling.PreemptNever)
			}),
			update: mkWorkload(func(w *scheduling.Workload) {
				w.Spec.PodGroupTemplates[0].PreemptionPolicy = new(scheduling.PreemptLowerPriority)
				w.Spec.PodGroupTemplates[1].PreemptionPolicy = new(scheduling.PreemptNever)
				w.Labels = map[string]string{"foo": "bar"}
			}),
		},
		"existing basic policy with all disruption mode": {
			old:    mkWorkload(withBasicAndAllDisruptionMode),
			update: mkWorkload(withBasicAndAllDisruptionMode, withLabel),
		},
		"existing nested composite pod group with basic policy and all disruption mode": {
			old:    mkWorkload(withNestedCPGBasicAndAllDisruptionMode),
			update: mkWorkload(withNestedCPGBasicAndAllDisruptionMode, withLabel),
		},
	}
	for name, tc := range successCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidateWorkloadUpdate(tc.update, tc.old)
		if len(errs) != 0 {
			t.Errorf("Expected success for %q: %v", name, errs)
		}
	}

	failureCases := map[string]struct {
		old    *scheduling.Workload
		update *scheduling.Workload
	}{
		"change name": {
			old: mkWorkload(),
			update: mkWorkload(func(w *scheduling.Workload) {
				w.Name += "bar"
			}),
		},
		"change namespace": {
			old: mkWorkload(),
			update: mkWorkload(func(w *scheduling.Workload) {
				w.Namespace += "bar"
			}),
		},
	}
	for name, tc := range failureCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidateWorkloadUpdate(tc.update, tc.old)
		if len(errs) == 0 {
			t.Errorf("Expected failure for %q", name)
		}
	}
}

// mkWorkload produces a Workload which passes validation with no tweaks.
func mkWorkload(tweaks ...func(w *scheduling.Workload)) *scheduling.Workload {
	w := &scheduling.Workload{
		ObjectMeta: metav1.ObjectMeta{Name: "workload", Namespace: "ns"},
		Spec: scheduling.WorkloadSpec{
			ControllerRef: &scheduling.TypedLocalObjectReference{
				APIGroup: "group",
				Kind:     "foo",
				Name:     "baz",
			},
			PodGroupTemplates: []scheduling.PodGroupTemplate{{
				Name: "group1",
				SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
					Basic: &scheduling.BasicSchedulingPolicy{},
				},
				SchedulingConstraints: &scheduling.PodGroupSchedulingConstraints{
					Topology: []scheduling.TopologyConstraint{
						{Key: "foo"},
					},
				},
			}, {
				Name: "group2",
				SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
					Gang: &scheduling.GangSchedulingPolicy{
						MinCount: 2,
					},
				},
				SchedulingConstraints: &scheduling.PodGroupSchedulingConstraints{
					Topology: []scheduling.TopologyConstraint{
						{Key: "foo"},
					},
				},
			}},
			CompositePodGroupTemplates: []scheduling.CompositePodGroupTemplate{{
				Name: "compositegroup1",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Basic: &scheduling.CompositeBasicSchedulingPolicy{},
				},
				SchedulingConstraints: &scheduling.CompositePodGroupSchedulingConstraints{
					Topology: []scheduling.TopologyConstraint{
						{Key: "foo"},
					},
				},
				PodGroupTemplates: []scheduling.PodGroupTemplate{
					{
						Name: "childgroup1",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Basic: &scheduling.BasicSchedulingPolicy{},
						},
						SchedulingConstraints: &scheduling.PodGroupSchedulingConstraints{
							Topology: []scheduling.TopologyConstraint{
								{Key: "foo"},
							},
						},
					},
				},
			}, {
				Name: "compositegroup2",
				SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
					Gang: &scheduling.CompositeGangSchedulingPolicy{
						MinGroupCount: 2,
					},
				},
				SchedulingConstraints: &scheduling.CompositePodGroupSchedulingConstraints{
					Topology: []scheduling.TopologyConstraint{
						{Key: "foo"},
					},
				},
				PodGroupTemplates: []scheduling.PodGroupTemplate{
					{
						Name: "childgroup2",
						SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
							Gang: &scheduling.GangSchedulingPolicy{
								MinCount: 2,
							},
						},
						SchedulingConstraints: &scheduling.PodGroupSchedulingConstraints{
							Topology: []scheduling.TopologyConstraint{
								{Key: "foo"},
							},
						},
					},
				},
			}},
		},
	}
	for _, tweak := range tweaks {
		tweak(w)
	}
	return w
}

func TestValidatePodGroup(t *testing.T) {
	successCases := map[string]*scheduling.PodGroup{
		"gang policy": mkPodGroup(),
		"gang policy with all disruption mode": mkPodGroup(func(pg *scheduling.PodGroup) {
			pg.Spec.DisruptionMode = &scheduling.DisruptionMode{
				All: &scheduling.AllDisruptionMode{},
			}
		}),
		"basic policy": mkPodGroup(func(pg *scheduling.PodGroup) {
			pg.Spec.SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
				Basic: &scheduling.BasicSchedulingPolicy{},
			}
		}),
		"basic policy with single disruption mode": mkPodGroup(func(pg *scheduling.PodGroup) {
			pg.Spec.SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
				Basic: &scheduling.BasicSchedulingPolicy{},
			}
			pg.Spec.DisruptionMode = &scheduling.DisruptionMode{
				Single: &scheduling.SingleDisruptionMode{},
			}
		}),
		"no scheduling constraints": mkPodGroup(func(pg *scheduling.PodGroup) {
			pg.Spec.SchedulingConstraints = nil
		}),
	}
	for name, podGroup := range successCases {
		errs := ValidatePodGroup(podGroup)
		if len(errs) != 0 {
			t.Errorf("Expected success for %q: %v", name, errs)
		}
	}

	failureCases := map[string]struct {
		podGroup     *scheduling.PodGroup
		expectedErrs field.ErrorList
	}{
		"basic policy with all disruption mode": {
			podGroup: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Spec.SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
					Basic: &scheduling.BasicSchedulingPolicy{},
				}
				pg.Spec.DisruptionMode = &scheduling.DisruptionMode{
					All: &scheduling.AllDisruptionMode{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "disruptionMode"), nil, `cannot have "all" disruption mode when scheduling policy is other than "gang"`),
			},
		},
		"no name": {
			podGroup: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Name = ""
			}),
			expectedErrs: field.ErrorList{
				field.Required(field.NewPath("metadata", "name"), "name or generateName is required"),
			},
		},
		"invalid name": {
			podGroup: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Name = ".podGroup"
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "name"), ".podGroup", "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"too long name": {
			podGroup: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Name = strings.Repeat("w", 254)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "name"), ".name", "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"no namespace": {
			podGroup: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Namespace = ""
			}),
			expectedErrs: field.ErrorList{
				field.Required(field.NewPath("metadata", "namespace"), "Required value"),
			},
		},
		"invalid namespace": {
			podGroup: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Namespace = ".ns"
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "namespace"), ".ns", "a DNS-1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"too long namespace": {
			podGroup: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Namespace = strings.Repeat("n", 64)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "namespace"), strings.Repeat("n", 64), "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
	}

	for name, tc := range failureCases {
		t.Run(name, func(t *testing.T) {
			errs := ValidatePodGroup(tc.podGroup)
			if len(errs) == 0 {
				t.Errorf("Expected failure")
				return
			}
			if len(errs) != len(tc.expectedErrs) {
				t.Errorf("Expected %d errors, got %d: %v", len(tc.expectedErrs), len(errs), errs)
				return
			}
			matcher := field.ErrorMatcher{}.ByType().ByField()
			matcher.Test(t, tc.expectedErrs, errs)
		})
	}
}

func TestValidatePodGroupUpdate(t *testing.T) {
	withBasicAndAllDisruptionMode := func(pg *scheduling.PodGroup) {
		pg.Spec.SchedulingPolicy = scheduling.PodGroupSchedulingPolicy{
			Basic: &scheduling.BasicSchedulingPolicy{},
		}
		pg.Spec.DisruptionMode = &scheduling.DisruptionMode{
			All: &scheduling.AllDisruptionMode{},
		}
	}
	withLabel := func(pg *scheduling.PodGroup) {
		pg.Labels = map[string]string{"foo": "bar"}
	}
	successCases := map[string]struct {
		old    *scheduling.PodGroup
		update *scheduling.PodGroup
	}{
		"no change": {
			old:    mkPodGroup(),
			update: mkPodGroup(),
		},
		"existing basic policy with all disruption mode": {
			old:    mkPodGroup(withBasicAndAllDisruptionMode),
			update: mkPodGroup(withBasicAndAllDisruptionMode, withLabel),
		},
		"status update": {
			old: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Status.Conditions = append(pg.Status.Conditions, metav1.Condition{
					Type:               scheduling.PodGroupInitiallyScheduled,
					Status:             metav1.ConditionFalse,
					Reason:             scheduling.PodGroupReasonUnschedulable,
					Message:            "Test status condition message",
					LastTransitionTime: metav1.Now(),
				})
			}),
			update: mkPodGroup(),
		},
	}
	for name, tc := range successCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidatePodGroupUpdate(tc.update, tc.old)
		if len(errs) != 0 {
			t.Errorf("Expected success for %q: %v", name, errs)
		}
	}

	failureCases := map[string]struct {
		old    *scheduling.PodGroup
		update *scheduling.PodGroup
	}{
		"change name": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Name += "bar"
			}),
		},
		"change namespace": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Namespace += "bar"
			}),
		},
	}
	for name, tc := range failureCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidatePodGroupUpdate(tc.update, tc.old)
		if len(errs) == 0 {
			t.Errorf("Expected failure for %q", name)
		}
	}
}

func TestValidatePodGroupStatusUpdate(t *testing.T) {
	now := metav1.Now()
	successCases := map[string]struct {
		old    *scheduling.PodGroup
		update *scheduling.PodGroup
	}{
		"no change": {
			old:    mkPodGroup(),
			update: mkPodGroup(),
		},
		"status update": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Status.Conditions = append(pg.Status.Conditions, metav1.Condition{
					Type:               scheduling.PodGroupInitiallyScheduled,
					Status:             metav1.ConditionFalse,
					Reason:             scheduling.PodGroupReasonUnschedulable,
					Message:            "Test status condition message",
					LastTransitionTime: now,
				})
			}),
		},
		"ok resource claim status": {
			old: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Spec.ResourceClaims = []scheduling.PodGroupResourceClaim{
					{Name: "my-claim", ResourceClaimName: new("a-claim")},
					{Name: "my-other-claim", ResourceClaimName: new("a-claim")},
				}
			}),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Spec.ResourceClaims = []scheduling.PodGroupResourceClaim{
					{Name: "my-claim", ResourceClaimName: new("a-claim")},
					{Name: "my-other-claim", ResourceClaimName: new("a-claim")},
				}
				pg.Status.ResourceClaimStatuses = []scheduling.PodGroupResourceClaimStatus{
					{Name: "my-claim", ResourceClaimName: new("foo-my-claim-12345")},
					{Name: "my-other-claim", ResourceClaimName: nil},
				}
			}),
		},
	}
	for name, tc := range successCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidatePodGroupUpdate(tc.update, tc.old)
		if len(errs) != 0 {
			t.Errorf("Expected success for %q: %v", name, errs)
		}
	}

	failureCases := map[string]struct {
		old    *scheduling.PodGroup
		update *scheduling.PodGroup
	}{
		"change name": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Name += "bar"
			}),
		},
		"change namespace": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Namespace += "bar"
			}),
		},
		"two conditions with the same type": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				condition := metav1.Condition{
					Type:               scheduling.PodGroupInitiallyScheduled,
					Status:             metav1.ConditionFalse,
					Reason:             scheduling.PodGroupReasonUnschedulable,
					Message:            "Test status condition message",
					LastTransitionTime: now,
				}
				pg.Status.Conditions = append(pg.Status.Conditions, condition, condition)
			}),
		},
		"unrecognized condition status": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               scheduling.PodGroupInitiallyScheduled,
						Status:             metav1.ConditionStatus("TrueOrFalse"),
						Reason:             scheduling.PodGroupReasonUnschedulable,
						Message:            "Test status condition message",
						LastTransitionTime: now,
					},
				}
				pg.Status.Conditions = append(pg.Status.Conditions, conditions...)
			}),
		},
		"empty condition reason": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               scheduling.PodGroupInitiallyScheduled,
						Status:             metav1.ConditionFalse,
						Message:            "Test status condition message",
						LastTransitionTime: now,
					},
				}
				pg.Status.Conditions = append(pg.Status.Conditions, conditions...)
			}),
		},
		"improper condition reason format": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               scheduling.PodGroupInitiallyScheduled,
						Status:             metav1.ConditionFalse,
						Reason:             "Sche duled",
						Message:            "Test status condition message",
						LastTransitionTime: now,
					},
				}
				pg.Status.Conditions = append(pg.Status.Conditions, conditions...)
			}),
		},
		"too long condition reason": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               scheduling.PodGroupInitiallyScheduled,
						Status:             metav1.ConditionFalse,
						Reason:             strings.Repeat("a", 1024+1),
						Message:            "Test status condition message",
						LastTransitionTime: now,
					},
				}
				pg.Status.Conditions = append(pg.Status.Conditions, conditions...)
			}),
		},
		"too long condition message": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               scheduling.PodGroupInitiallyScheduled,
						Status:             metav1.ConditionFalse,
						Reason:             scheduling.PodGroupReasonUnschedulable,
						Message:            strings.Repeat("a", 32*1024+1),
						LastTransitionTime: now,
					},
				}
				pg.Status.Conditions = append(pg.Status.Conditions, conditions...)
			}),
		},
		"non-existent resource claim in status": {
			old: mkPodGroup(),
			update: mkPodGroup(func(pg *scheduling.PodGroup) {
				pg.Status.ResourceClaimStatuses = []scheduling.PodGroupResourceClaimStatus{
					{Name: "no-such-claim", ResourceClaimName: new("my-claim")},
				}
			}),
		},
	}
	for name, tc := range failureCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidatePodGroupStatusUpdate(tc.update, tc.old)
		if len(errs) == 0 {
			t.Errorf("Expected failure for %q", name)
		}
	}
}

// mkPodGroup produces a PodGroup which passes validation with no tweaks.
func mkPodGroup(tweaks ...func(pg *scheduling.PodGroup)) *scheduling.PodGroup {
	pg := &scheduling.PodGroup{
		ObjectMeta: metav1.ObjectMeta{Name: "workload", Namespace: "ns"},
		Spec: scheduling.PodGroupSpec{
			WorkloadRef: &scheduling.WorkloadReference{
				WorkloadName: "w",
				TemplateName: "t1",
			},
			SchedulingPolicy: scheduling.PodGroupSchedulingPolicy{
				Gang: &scheduling.GangSchedulingPolicy{
					MinCount: 5,
				},
			},
			SchedulingConstraints: &scheduling.PodGroupSchedulingConstraints{
				Topology: []scheduling.TopologyConstraint{
					{Key: "foo"},
				},
			},
		},
	}
	for _, tweak := range tweaks {
		tweak(pg)
	}
	return pg
}

func TestValidateCompositePodGroup(t *testing.T) {
	successCases := map[string]*scheduling.CompositePodGroup{
		"gang policy": mkCompositePodGroup(),
		"gang policy with all disruption mode": mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
			cpg.Spec.DisruptionMode = &scheduling.CompositeDisruptionMode{
				All: &scheduling.AllCompositeDisruptionMode{},
			}
		}),
		"basic policy": mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
			cpg.Spec.SchedulingPolicy = scheduling.CompositePodGroupSchedulingPolicy{
				Basic: &scheduling.CompositeBasicSchedulingPolicy{},
			}
		}),
		"basic policy with single disruption mode": mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
			cpg.Spec.SchedulingPolicy = scheduling.CompositePodGroupSchedulingPolicy{
				Basic: &scheduling.CompositeBasicSchedulingPolicy{},
			}
			cpg.Spec.DisruptionMode = &scheduling.CompositeDisruptionMode{
				Single: &scheduling.SingleCompositeDisruptionMode{},
			}
		}),
		"no scheduling constraints": mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
			cpg.Spec.SchedulingConstraints = nil
		}),
	}
	for name, cpg := range successCases {
		errs := ValidateCompositePodGroup(cpg)
		if len(errs) != 0 {
			t.Errorf("Expected success for %q: %v", name, errs)
		}
	}

	failureCases := map[string]struct {
		cpg          *scheduling.CompositePodGroup
		expectedErrs field.ErrorList
	}{
		"basic policy with all disruption mode": {
			cpg: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Spec.SchedulingPolicy = scheduling.CompositePodGroupSchedulingPolicy{
					Basic: &scheduling.CompositeBasicSchedulingPolicy{},
				}
				cpg.Spec.DisruptionMode = &scheduling.CompositeDisruptionMode{
					All: &scheduling.AllCompositeDisruptionMode{},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "disruptionMode"), nil, `cannot have "all" disruption mode when scheduling policy is other than "gang"`),
			},
		},
		"no name": {
			cpg: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Name = ""
			}),
			expectedErrs: field.ErrorList{
				field.Required(field.NewPath("metadata", "name"), "name or generateName is required"),
			},
		},
		"invalid name": {
			cpg: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Name = ".cpg"
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "name"), ".cpg", "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"too long name": {
			cpg: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Name = strings.Repeat("w", 254)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "name"), ".name", "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"no namespace": {
			cpg: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Namespace = ""
			}),
			expectedErrs: field.ErrorList{
				field.Required(field.NewPath("metadata", "namespace"), "Required value"),
			},
		},
		"invalid namespace": {
			cpg: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Namespace = ".ns"
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "namespace"), ".ns", "a DNS-1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
		"too long namespace": {
			cpg: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Namespace = strings.Repeat("n", 64)
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("metadata", "namespace"), strings.Repeat("n", 64), "a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')"),
			},
		},
	}

	for name, tc := range failureCases {
		t.Run(name, func(t *testing.T) {
			errs := ValidateCompositePodGroup(tc.cpg)
			if len(errs) == 0 {
				t.Errorf("Expected failure")
				return
			}
			if len(errs) != len(tc.expectedErrs) {
				t.Errorf("Expected %d errors, got %d: %v", len(tc.expectedErrs), len(errs), errs)
				return
			}
			matcher := field.ErrorMatcher{}.ByType().ByField()
			matcher.Test(t, tc.expectedErrs, errs)
		})
	}
}

func TestValidateCompositePodGroupUpdate(t *testing.T) {
	withBasicAndAllDisruptionMode := func(cpg *scheduling.CompositePodGroup) {
		cpg.Spec.SchedulingPolicy = scheduling.CompositePodGroupSchedulingPolicy{
			Basic: &scheduling.CompositeBasicSchedulingPolicy{},
		}
		cpg.Spec.DisruptionMode = &scheduling.CompositeDisruptionMode{
			All: &scheduling.AllCompositeDisruptionMode{},
		}
	}
	withLabel := func(cpg *scheduling.CompositePodGroup) {
		cpg.Labels = map[string]string{"foo": "bar"}
	}
	successCases := map[string]struct {
		old    *scheduling.CompositePodGroup
		update *scheduling.CompositePodGroup
	}{
		"no change": {
			old:    mkCompositePodGroup(),
			update: mkCompositePodGroup(),
		},
		"existing basic policy with all disruption mode": {
			old:    mkCompositePodGroup(withBasicAndAllDisruptionMode),
			update: mkCompositePodGroup(withBasicAndAllDisruptionMode, withLabel),
		},
		"status update": {
			old: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Status.Conditions = append(cpg.Status.Conditions, metav1.Condition{
					Type:               "CompositePodGroupInitiallyScheduled",
					Status:             metav1.ConditionFalse,
					Reason:             "Unschedulable",
					Message:            "Test status condition message",
					LastTransitionTime: metav1.Now(),
				})
			}),
			update: mkCompositePodGroup(),
		},
	}
	for name, tc := range successCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidateCompositePodGroupUpdate(tc.update, tc.old)
		if len(errs) != 0 {
			t.Errorf("Expected success for %q: %v", name, errs)
		}
	}

	failureCases := map[string]struct {
		old    *scheduling.CompositePodGroup
		update *scheduling.CompositePodGroup
	}{
		"change name": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Name += "bar"
			}),
		},
		"change namespace": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Namespace += "bar"
			}),
		},
	}
	for name, tc := range failureCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidateCompositePodGroupUpdate(tc.update, tc.old)
		if len(errs) == 0 {
			t.Errorf("Expected failure for %q", name)
		}
	}
}

func TestValidateCompositePodGroupStatusUpdate(t *testing.T) {
	now := metav1.Now()
	successCases := map[string]struct {
		old    *scheduling.CompositePodGroup
		update *scheduling.CompositePodGroup
	}{
		"no change": {
			old:    mkCompositePodGroup(),
			update: mkCompositePodGroup(),
		},
		"status update": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Status.Conditions = append(cpg.Status.Conditions, metav1.Condition{
					Type:               "CompositePodGroupInitiallyScheduled",
					Status:             metav1.ConditionFalse,
					Reason:             "Unschedulable",
					Message:            "Test status condition message",
					LastTransitionTime: now,
				})
			}),
		},
	}
	for name, tc := range successCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidateCompositePodGroupUpdate(tc.update, tc.old)
		if len(errs) != 0 {
			t.Errorf("Expected success for %q: %v", name, errs)
		}
	}

	failureCases := map[string]struct {
		old    *scheduling.CompositePodGroup
		update *scheduling.CompositePodGroup
	}{
		"change name": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Name += "bar"
			}),
		},
		"change namespace": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				cpg.Namespace += "bar"
			}),
		},
		"two conditions with the same type": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				condition := metav1.Condition{
					Type:               "CompositePodGroupInitiallyScheduled",
					Status:             metav1.ConditionFalse,
					Reason:             "Unschedulable",
					Message:            "Test status condition message",
					LastTransitionTime: now,
				}
				cpg.Status.Conditions = append(cpg.Status.Conditions, condition, condition)
			}),
		},
		"unrecognized condition status": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               "CompositePodGroupInitiallyScheduled",
						Status:             metav1.ConditionStatus("TrueOrFalse"),
						Reason:             "Unschedulable",
						Message:            "Test status condition message",
						LastTransitionTime: now,
					},
				}
				cpg.Status.Conditions = append(cpg.Status.Conditions, conditions...)
			}),
		},
		"empty condition reason": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               "CompositePodGroupInitiallyScheduled",
						Status:             metav1.ConditionFalse,
						Message:            "Test status condition message",
						LastTransitionTime: now,
					},
				}
				cpg.Status.Conditions = append(cpg.Status.Conditions, conditions...)
			}),
		},
		"improper condition reason format": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               "CompositePodGroupInitiallyScheduled",
						Status:             metav1.ConditionFalse,
						Reason:             "Sche duled",
						Message:            "Test status condition message",
						LastTransitionTime: now,
					},
				}
				cpg.Status.Conditions = append(cpg.Status.Conditions, conditions...)
			}),
		},
		"too long condition reason": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               "CompositePodGroupInitiallyScheduled",
						Status:             metav1.ConditionFalse,
						Reason:             strings.Repeat("a", 1024+1),
						Message:            "Test status condition message",
						LastTransitionTime: now,
					},
				}
				cpg.Status.Conditions = append(cpg.Status.Conditions, conditions...)
			}),
		},
		"too long condition message": {
			old: mkCompositePodGroup(),
			update: mkCompositePodGroup(func(cpg *scheduling.CompositePodGroup) {
				conditions := []metav1.Condition{
					{
						Type:               "CompositePodGroupInitiallyScheduled",
						Status:             metav1.ConditionFalse,
						Reason:             "Unschedulable",
						Message:            strings.Repeat("a", 32*1024+1),
						LastTransitionTime: now,
					},
				}
				cpg.Status.Conditions = append(cpg.Status.Conditions, conditions...)
			}),
		},
	}
	for name, tc := range failureCases {
		tc.old.ResourceVersion = "0"
		tc.update.ResourceVersion = "1"
		errs := ValidateCompositePodGroupStatusUpdate(tc.update, tc.old)
		if len(errs) == 0 {
			t.Errorf("Expected failure for %q", name)
		}
	}
}

// mkCompositePodGroup produces a CompositePodGroup which passes validation with no tweaks.
func mkCompositePodGroup(tweaks ...func(cpg *scheduling.CompositePodGroup)) *scheduling.CompositePodGroup {
	cpg := &scheduling.CompositePodGroup{
		ObjectMeta: metav1.ObjectMeta{Name: "workload", Namespace: "ns"},
		Spec: scheduling.CompositePodGroupSpec{
			WorkloadRef: &scheduling.WorkloadReference{
				WorkloadName: "w",
				TemplateName: "t1",
			},
			SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
				Gang: &scheduling.CompositeGangSchedulingPolicy{
					MinGroupCount: 5,
				},
			},
			SchedulingConstraints: &scheduling.CompositePodGroupSchedulingConstraints{
				Topology: []scheduling.TopologyConstraint{
					{Key: "foo"},
				},
			},
		},
	}
	for _, tweak := range tweaks {
		tweak(cpg)
	}
	return cpg
}
