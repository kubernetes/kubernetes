# Selector semantics in API types

Kubernetes built-in APIs use two shapes of label selector. Their nil/empty
semantics are not the same, and every selector field must say which shape it is
and what happens when the selector is null or empty.

## Legacy `map[string]string` selectors

Fields such as `ServiceSpec.selector`, `ReplicationControllerSpec.selector`,
`PodSpec.nodeSelector` and `Scheduling.nodeSelector` (reached through
`RuntimeClassSpec.scheduling`) are legacy `map[string]string` selectors. JSON cannot distinguish a null map from an
empty map once `omitempty` has been applied, and `labels.SelectorFromSet`,
`labels.ValidatedSelectorFromSet` and `labels.SelectorFromValidatedSet` in
`staging/src/k8s.io/apimachinery/pkg/labels/selector.go` treat nil and empty
sets identically.

- Fields of this shape MUST NOT distinguish nil from empty.
- Their comments MUST state what a null or empty selector does for that field,
  using "null or empty" (or "not present or empty") as one condition, not two.

## `metav1.LabelSelector` selectors

`metav1.LabelSelector` is defined in
`staging/src/k8s.io/apimachinery/pkg/apis/meta/v1/types.go`.
`metav1.LabelSelectorAsSelector` in
`staging/src/k8s.io/apimachinery/pkg/apis/meta/v1/helpers.go` converts a nil
`*LabelSelector` to `labels.Nothing()` (matches no objects) and a non-nil
selector with no `matchLabels` or `matchExpressions` to `labels.Everything()`
(matches all objects).

- A field MAY distinguish null from empty ONLY IF the field is a pointer.
  A `metav1.LabelSelector` value field has no null state; an unset value is
  defaulted to an empty selector where defaulting applies.
- Code that receives a `*LabelSelector` must not depend on the conversion's
  nil/empty distinction unless the field's own comment documents it.
- Validation, defaulting and conversion may normalize a null selector into an
  empty one; the field comment must describe the behavior after defaulting.

## Canonical wording

State the conditions explicitly in the field's comment, naming the objects
being selected. The wording depends on the field's shape:

- A `*metav1.LabelSelector` field may have two different behaviors, so use two
  statements, replacing `<field>` and `<objects>` with the field's own terms:

```
// A null <field> ... <objects>. An empty <field> ... <objects>.
```

- A legacy `map[string]string` field has one behavior for both conditions, so
  use one statement:

```
// A null or empty <field> ... <objects>.
```

- A `metav1.LabelSelector` value field has no null state. State what an empty
  selector does and, where defaulting applies, that an unset field defaults to
  an empty selector. Do not write a separate null behavior for it.

Examples already in the API:

- `staging/src/k8s.io/api/core/v1/types.go`,
  `ClusterTrustBundleProjection.labelSelector`: "If unset, interpreted as
  \"match nothing\". If set but empty, interpreted as \"match everything\"."
- `staging/src/k8s.io/api/core/v1/types.go`, `ServiceSpec.selector`:
  "If empty or not present, the service is assumed to have an external process
  managing its endpoints" (legacy map: nil and empty are one condition).
- `staging/src/k8s.io/api/networking/v1/types.go`,
  `NetworkPolicySpec.podSelector`: "An empty selector matches all pods in the
  policy's namespace" with "If it is not specified, it defaults to an empty
  selector" (value field: null and empty converge).

## Enforcement

`hack/verify-selector-docs.py` checks the comment of every
`metav1.LabelSelector` field (pointer, value or slice) and every
selector-named `map[string]string` field under
`staging/src/k8s.io/api/*/v*/types.go`. It requires an explicit statement
about an empty selector and an explicit statement about a null/unset selector,
using the phrases in "Canonical wording" above; unrelated prose that happens
to contain "null", "unset" or "empty" does not pass. It does not verify that
the stated behavior is correct; that is an API review decision.

Fields that do not pass are listed by stable `path:Struct.Field` keys in
`hack/.selector_docs_failures`; the list may only shrink. To fix a listed
field, write the statements for its shape from "Canonical wording" above in
its comment and remove its entry from the list.
