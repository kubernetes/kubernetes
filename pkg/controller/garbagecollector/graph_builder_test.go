/*
Copyright 2020 The Kubernetes Authors.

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

package garbagecollector

import (
	"reflect"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
)

func TestGetAlternateOwnerIdentity(t *testing.T) {
	ns1child1 := makeID("v1", "Child", "ns1", "child1", "childuid11")
	ns1child2 := makeID("v1", "Child", "ns1", "child2", "childuid12")

	ns2child1 := makeID("v1", "Child", "ns2", "child1", "childuid21")

	clusterchild1 := makeID("v1", "Child", "", "child1", "childuidc1")

	var (
		nsabsentparentns1 = makeID("v1", "NSParent", "ns1", "parentname", "parentuid")
		nsabsentparentns2 = makeID("v1", "NSParent", "ns2", "parentname", "parentuid")

		nsabsentparent_version = makeID("xx", "NSParent", "ns1", "parentname", "parentuid")
		nsabsentparent_kind    = makeID("v1", "xxxxxxxx", "ns1", "parentname", "parentuid")
		nsabsentparent_name    = makeID("v1", "NSParent", "ns1", "xxxxxxxxxx", "parentuid")

		clusterabsentparent         = makeID("v1", "ClusterParent", "", "parentname", "parentuid")
		clusterabsentparent_version = makeID("xx", "ClusterParent", "", "parentname", "parentuid")
		clusterabsentparent_kind    = makeID("v1", "xxxxxxxxxxxxx", "", "parentname", "parentuid")
		clusterabsentparent_name    = makeID("v1", "ClusterParent", "", "xxxxxxxxxx", "parentuid")

		clusterabsentparent_ns1_version = makeID("xx", "ClusterParent", "ns1", "parentname", "parentuid")
		clusterabsentparent_ns1_kind    = makeID("v1", "xxxxxxxxxxxxx", "ns1", "parentname", "parentuid")
	)

	orderedNamespacedReferences := []objectReference{
		makeID("v1", "kind", "ns1", "name", "uid"),
		makeID("v2", "kind", "ns1", "name", "uid"),
		makeID("v3", "kind", "ns1", "name", "uid"),
		makeID("v4", "kind", "ns1", "name", "uid"),
		makeID("v5", "kind", "ns1", "name", "uid"),
	}
	orderedClusterReferences := []objectReference{
		makeID("v1", "kind", "", "name", "uid"),
		makeID("v2", "kind", "", "name", "uid"),
		makeID("v3", "kind", "", "name", "uid"),
		makeID("v4", "kind", "", "name", "uid"),
		makeID("v5", "kind", "", "name", "uid"),
	}

	testcases := []struct {
		name              string
		deps              []*node
		verifiedAbsent    objectReference
		expectedAlternate *objectReference
	}{
		{
			name: "namespaced alternate version",
			deps: []*node{
				makeNode(ns1child1, withOwners(nsabsentparentns1)),
				makeNode(ns1child2, withOwners(nsabsentparent_version)),
			},
			verifiedAbsent:    nsabsentparentns1,
			expectedAlternate: &nsabsentparent_version, // switch to alternate version
		},
		{
			name: "namespaced alternate kind",
			deps: []*node{
				makeNode(ns1child1, withOwners(nsabsentparentns1)),
				makeNode(ns1child2, withOwners(nsabsentparent_kind)),
			},
			verifiedAbsent:    nsabsentparentns1,
			expectedAlternate: &nsabsentparent_kind, // switch to alternate kind
		},
		{
			name: "namespaced alternate namespace",
			deps: []*node{
				makeNode(ns1child1, withOwners(nsabsentparentns1)),
				makeNode(ns2child1, withOwners(nsabsentparentns2)),
			},
			verifiedAbsent:    nsabsentparentns1,
			expectedAlternate: &nsabsentparentns2, // switch to alternate namespace
		},
		{
			name: "namespaced alternate name",
			deps: []*node{
				makeNode(ns1child1, withOwners(nsabsentparentns1)),
				makeNode(ns1child1, withOwners(nsabsentparent_name)),
			},
			verifiedAbsent:    nsabsentparentns1,
			expectedAlternate: &nsabsentparent_name, // switch to alternate name
		},

		{
			name: "cluster alternate version",
			deps: []*node{
				makeNode(ns1child1, withOwners(clusterabsentparent)),
				makeNode(ns1child2, withOwners(clusterabsentparent_version)),
			},
			verifiedAbsent:    clusterabsentparent,
			expectedAlternate: &clusterabsentparent_ns1_version, // switch to alternate version, namespaced to new dependent since we don't know the version is cluster-scoped
		},
		{
			name: "cluster alternate kind",
			deps: []*node{
				makeNode(ns1child1, withOwners(clusterabsentparent)),
				makeNode(ns1child2, withOwners(clusterabsentparent_kind)),
			},
			verifiedAbsent:    clusterabsentparent,
			expectedAlternate: &clusterabsentparent_ns1_kind, // switch to alternate kind, namespaced to new dependent since we don't know the new kind is cluster-scoped
		},
		{
			name: "cluster alternate namespace",
			deps: []*node{
				makeNode(ns1child1, withOwners(clusterabsentparent)),
				makeNode(ns2child1, withOwners(clusterabsentparent)),
			},
			verifiedAbsent:    clusterabsentparent,
			expectedAlternate: nil, // apiVersion/kind verified cluster-scoped, namespace delta ignored, no alternates found
		},
		{
			name: "cluster alternate name",
			deps: []*node{
				makeNode(ns1child1, withOwners(clusterabsentparent)),
				makeNode(ns1child1, withOwners(clusterabsentparent_name)),
			},
			verifiedAbsent:    clusterabsentparent,
			expectedAlternate: &clusterabsentparent_name, // switch to alternate name, apiVersion/kind verified cluster-scoped, namespace dropped
		},

		{
			name: "namespaced ref from namespaced child returns first if absent is sorted last",
			deps: []*node{
				makeNode(ns1child1, withOwners(orderedNamespacedReferences...)),
			},
			verifiedAbsent:    orderedNamespacedReferences[len(orderedNamespacedReferences)-1],
			expectedAlternate: &orderedNamespacedReferences[0],
		},
		{
			name: "namespaced ref from namespaced child returns next after absent",
			deps: []*node{
				makeNode(ns1child1, withOwners(orderedNamespacedReferences...)),
			},
			verifiedAbsent:    orderedNamespacedReferences[len(orderedNamespacedReferences)-2],
			expectedAlternate: &orderedNamespacedReferences[len(orderedNamespacedReferences)-1],
		},

		{
			name: "cluster ref from cluster child returns first if absent is sorted last",
			deps: []*node{
				makeNode(clusterchild1, withOwners(orderedClusterReferences...)),
			},
			verifiedAbsent:    orderedClusterReferences[len(orderedClusterReferences)-1],
			expectedAlternate: &orderedClusterReferences[0],
		},
		{
			name: "cluster ref from cluster child returns next after absent",
			deps: []*node{
				makeNode(clusterchild1, withOwners(orderedClusterReferences...)),
			},
			verifiedAbsent:    orderedClusterReferences[len(orderedClusterReferences)-2],
			expectedAlternate: &orderedClusterReferences[len(orderedClusterReferences)-1],
		},

		{
			name: "ignore unrelated",
			deps: []*node{
				makeNode(ns1child1, withOwners(clusterabsentparent, makeID("v1", "Parent", "ns1", "name", "anotheruid"))),
			},
			verifiedAbsent:    clusterabsentparent,
			expectedAlternate: nil,
		},
		{
			name: "ignore matches",
			deps: []*node{
				makeNode(ns1child1, withOwners(clusterabsentparent, clusterabsentparent)),
			},
			verifiedAbsent:    clusterabsentparent,
			expectedAlternate: nil,
		},
		{
			name: "collapse duplicates",
			deps: []*node{
				makeNode(clusterchild1, withOwners(clusterabsentparent, clusterabsentparent_kind, clusterabsentparent_kind)),
			},
			verifiedAbsent:    clusterabsentparent,
			expectedAlternate: &clusterabsentparent_kind,
		},
	}

	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			alternate := getAlternateOwnerIdentity(tc.deps, tc.verifiedAbsent)
			if !reflect.DeepEqual(alternate, tc.expectedAlternate) {
				t.Errorf("expected\n%#v\ngot\n%#v", tc.expectedAlternate, alternate)
			}
		})
	}
}

func TestCanIgnoreUpdate(t *testing.T) {
	now := metav1.Now()
	ownerA := metav1.OwnerReference{APIVersion: "v1", Kind: "Pod", Name: "p1", UID: "u1", BlockOwnerDeletion: ptr.To(true)}
	ownerB := metav1.OwnerReference{APIVersion: "v1", Kind: "Pod", Name: "p2", UID: "u2"}

	makeObj := func(uid types.UID, owners []metav1.OwnerReference, deleting bool) *metav1.PartialObjectMetadata {
		obj := &metav1.PartialObjectMetadata{
			ObjectMeta: metav1.ObjectMeta{
				Namespace:       "default",
				Name:            "item",
				UID:             uid,
				OwnerReferences: owners,
			},
		}
		if deleting {
			obj.DeletionTimestamp = &now
		}
		return obj
	}

	observedNode := &node{identity: makeID("v1", "ConfigMap", "default", "item", "uid-observed"), virtual: false}
	virtualNode := &node{identity: makeID("v1", "ConfigMap", "default", "item", "uid-virtual"), virtual: true}

	gb := &GraphBuilder{
		uidToNode: &concurrentUIDToNode{
			uidToNode: map[types.UID]*node{
				observedNode.identity.UID: observedNode,
				virtualNode.identity.UID:  virtualNode,
			},
		},
	}

	tests := []struct {
		name string
		old  interface{}
		new  interface{}
		want bool
	}{
		{
			name: "observed no-op update ignored",
			old:  makeObj("uid-observed", []metav1.OwnerReference{ownerA}, false),
			new:  makeObj("uid-observed", []metav1.OwnerReference{ownerA}, false),
			want: true,
		},
		{
			name: "unrecorded node not ignored",
			old:  makeObj("uid-missing", nil, false),
			new:  makeObj("uid-missing", nil, false),
			want: false,
		},
		{
			name: "virtual unobserved node not ignored",
			old:  makeObj("uid-virtual", nil, false),
			new:  makeObj("uid-virtual", nil, false),
			want: false,
		},
		{
			name: "uid change not ignored",
			old:  makeObj("uid-observed", nil, false),
			new:  makeObj("uid-other", nil, false),
			want: false,
		},
		{
			name: "ownerRefs change not ignored",
			old:  makeObj("uid-observed", []metav1.OwnerReference{ownerA}, false),
			new:  makeObj("uid-observed", []metav1.OwnerReference{ownerB}, false),
			want: false,
		},
		{
			name: "blockOwnerDeletion change not ignored",
			old:  makeObj("uid-observed", []metav1.OwnerReference{ownerA}, false),
			new:  makeObj("uid-observed", []metav1.OwnerReference{{APIVersion: "v1", Kind: "Pod", Name: "p1", UID: "u1", BlockOwnerDeletion: ptr.To(false)}}, false),
			want: false,
		},
		{
			name: "deletion transition not ignored",
			old:  makeObj("uid-observed", nil, false),
			new:  makeObj("uid-observed", nil, true),
			want: false,
		},
		{
			name: "already deleting object not ignored",
			old:  makeObj("uid-observed", nil, true),
			new:  makeObj("uid-observed", nil, true),
			want: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := gb.canIgnoreUpdate(tc.old, tc.new); got != tc.want {
				t.Errorf("canIgnoreUpdate() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestReferencesDiffsFastPaths(t *testing.T) {
	ref := func(uid types.UID, block bool) metav1.OwnerReference {
		return metav1.OwnerReference{
			APIVersion:         "v1",
			Kind:               "Owner",
			Name:               string(uid),
			UID:                uid,
			BlockOwnerDeletion: ptr.To(block),
		}
	}

	r1 := ref("u1", true)
	r1Unblocked := ref("u1", false)
	r2 := ref("u2", true)
	r3 := ref("u3", true)
	r4 := ref("u4", false)
	r5 := ref("u5", true)

	tests := []struct {
		name        string
		oldRefs     []metav1.OwnerReference
		newRefs     []metav1.OwnerReference
		wantAdded   []metav1.OwnerReference
		wantRemoved []metav1.OwnerReference
		wantChanged []ownerRefPair
	}{
		{name: "both empty"},
		{name: "single equal", oldRefs: []metav1.OwnerReference{r1}, newRefs: []metav1.OwnerReference{r1}},
		{name: "single changed", oldRefs: []metav1.OwnerReference{r1}, newRefs: []metav1.OwnerReference{r1Unblocked}, wantChanged: []ownerRefPair{{oldRef: r1, newRef: r1Unblocked}}},
		{name: "single replaced", oldRefs: []metav1.OwnerReference{r1}, newRefs: []metav1.OwnerReference{r2}, wantAdded: []metav1.OwnerReference{r2}, wantRemoved: []metav1.OwnerReference{r1}},
		{name: "small mixed", oldRefs: []metav1.OwnerReference{r1, r2}, newRefs: []metav1.OwnerReference{r2, r1Unblocked, r3}, wantAdded: []metav1.OwnerReference{r3}, wantChanged: []ownerRefPair{{oldRef: r1, newRef: r1Unblocked}}},
		{name: "duplicate old uid deduped on remove", oldRefs: []metav1.OwnerReference{r1, r1}, newRefs: nil, wantRemoved: []metav1.OwnerReference{r1}},
		{name: "more than 4 refs", oldRefs: []metav1.OwnerReference{r1, r2, r3, r4, r5}, newRefs: []metav1.OwnerReference{r1, r2, r3, r4}, wantRemoved: []metav1.OwnerReference{r5}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			added, removed, changed := referencesDiffs(tc.oldRefs, tc.newRefs)
			if !reflect.DeepEqual(added, tc.wantAdded) || !reflect.DeepEqual(removed, tc.wantRemoved) || !reflect.DeepEqual(changed, tc.wantChanged) {
				t.Errorf("referencesDiffs() = (added=%v, removed=%v, changed=%v), want (added=%v, removed=%v, changed=%v)",
					added, removed, changed, tc.wantAdded, tc.wantRemoved, tc.wantChanged)
			}
		})
	}
}
