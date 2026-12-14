/*
Copyright 2025 The Kubernetes Authors.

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

// This file defines the scheduling framework plugin interfaces.

package framework

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/google/go-cmp/cmp"         //nolint:depguard
	"github.com/google/go-cmp/cmp/cmpopts" //nolint:depguard
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/client-go/informers"
	clientset "k8s.io/client-go/kubernetes"
	restclient "k8s.io/client-go/rest"
	"k8s.io/client-go/tools/events"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/klog/v2"
	extenderv1 "k8s.io/kube-scheduler/extender/v1"
)

// Code is the Status code/type which is returned from plugins.
type Code int

// These are predefined codes used in a Status.
// Note: when you add a new status, you have to add it in `codes` slice below.
const (
	// Success means that plugin ran correctly and found pod schedulable.
	// NOTE: A nil status is also considered as "Success".
	Success Code = iota
	// Error is one of the failures, used for internal plugin errors, unexpected input, etc.
	// Plugin shouldn't return this code for expected failures, like Unschedulable.
	// Since it's the unexpected failure, the scheduling queue registers the pod without unschedulable plugins.
	// Meaning, the Pod will be requeued to activeQ/backoffQ soon.
	Error
	// Unschedulable is one of the failures, used when a plugin finds a pod unschedulable.
	// If it's returned from PreFilter or Filter, the scheduler might attempt to
	// run other postFilter plugins like preemption to get this pod scheduled.
	// Use UnschedulableAndUnresolvable to make the scheduler skipping other postFilter plugins.
	// The accompanying status message should explain why the pod is unschedulable.
	//
	// We regard the backoff as a penalty of wasting the scheduling cycle.
	// When the scheduling queue requeues Pods, which was rejected with Unschedulable in the last scheduling,
	// the Pod goes through backoff.
	Unschedulable
	// UnschedulableAndUnresolvable is used when a plugin finds a pod unschedulable and
	// other postFilter plugins like preemption would not change anything.
	// See the comment on PostFilter interface for more details about how PostFilter should handle this status.
	// Plugins should return Unschedulable if it is possible that the pod can get scheduled
	// after running other postFilter plugins.
	// The accompanying status message should explain why the pod is unschedulable.
	//
	// We regard the backoff as a penalty of wasting the scheduling cycle.
	// When the scheduling queue requeues Pods, which was rejected with UnschedulableAndUnresolvable in the last scheduling,
	// the Pod goes through backoff.
	UnschedulableAndUnresolvable
	// Wait is used in the following scenarios:
	// - when a Permit plugin finds a pod scheduling should wait.
	// - when a PlacementFeasible plugin finds a pod group cannot be scheduled in the current partially evaluated placement,
	//   but may become schedulable once more pods are evaluated.
	Wait
	// Skip is used in the following scenarios:
	// - when a Bind plugin chooses to skip binding.
	// - when a PreFilter plugin returns Skip so that coupled Filter plugin/PreFilterExtensions() will be skipped.
	// - when a PreScore plugin returns Skip so that coupled Score plugin will be skipped.
	Skip
	// Pending means that the scheduling process is finished successfully,
	// but the plugin wants to stop the scheduling cycle/binding cycle here.
	//
	// For example, if your plugin has to notify the scheduling result to an external component,
	// and wait for it to complete something **before** binding.
	// It's different from when to return Unschedulable/UnschedulableAndUnresolvable,
	// because in this case, the scheduler decides where the Pod can go successfully,
	// but we need to wait for the external component to do something based on that scheduling result.
	//
	// We regard the backoff as a penalty of wasting the scheduling cycle.
	// In the case of returning Pending, we cannot say the scheduling cycle is wasted
	// because the scheduling result is used to proceed the Pod's scheduling forward,
	// that particular scheduling cycle is failed though.
	// So, Pods rejected by such reasons don't need to suffer a penalty (backoff).
	// When the scheduling queue requeues Pods, which was rejected with Pending in the last scheduling,
	// the Pod goes to activeQ directly ignoring backoff.
	Pending
)

// This list should be exactly the same as the codes iota defined above in the same order.
var codes = []string{"Success", "Error", "Unschedulable", "UnschedulableAndUnresolvable", "Wait", "Skip", "Pending"}

func (c Code) String() string {
	return codes[c]
}

// Status indicates the result of running a plugin. It consists of a code, a
// message, (optionally) an error, and a plugin name it fails by.
// When the status code is not Success, the reasons should explain why.
// And, when code is Success, all the other fields should be empty.
// NOTE: A nil Status is also considered as Success.
type Status struct {
	code    Code
	reasons []string
	err     error
	// plugin is an optional field that records the plugin name causes this status.
	// It's set by the framework when code is Unschedulable, UnschedulableAndUnresolvable or Pending.
	plugin string
}

func (s *Status) WithError(err error) *Status {
	s.err = err
	return s
}

// Code returns code of the Status.
func (s *Status) Code() Code {
	if s == nil {
		return Success
	}
	return s.code
}

// Message returns a concatenated message on reasons of the Status.
func (s *Status) Message() string {
	if s == nil {
		return ""
	}
	return strings.Join(s.Reasons(), ", ")
}

// SetPlugin sets the given plugin name to s.plugin.
func (s *Status) SetPlugin(plugin string) {
	s.plugin = plugin
}

// WithPlugin sets the given plugin name to s.plugin,
// and returns the given status object.
func (s *Status) WithPlugin(plugin string) *Status {
	s.SetPlugin(plugin)
	return s
}

// Plugin returns the plugin name which caused this status.
func (s *Status) Plugin() string {
	return s.plugin
}

// Reasons returns reasons of the Status.
func (s *Status) Reasons() []string {
	if s.err != nil {
		return append([]string{s.err.Error()}, s.reasons...)
	}
	return s.reasons
}

// AppendReason appends given reason to the Status.
func (s *Status) AppendReason(reason string) {
	s.reasons = append(s.reasons, reason)
}

// IsSuccess returns true if and only if "Status" is nil or Code is "Success".
func (s *Status) IsSuccess() bool {
	return s.Code() == Success
}

// IsWait returns true if and only if "Status" is non-nil and its Code is "Wait".
func (s *Status) IsWait() bool {
	return s.Code() == Wait
}

// IsSkip returns true if and only if "Status" is non-nil and its Code is "Skip".
func (s *Status) IsSkip() bool {
	return s.Code() == Skip
}

// IsRejected returns true if "Status" is Unschedulable (Unschedulable, UnschedulableAndUnresolvable, or Pending).
func (s *Status) IsRejected() bool {
	code := s.Code()
	return code == Unschedulable || code == UnschedulableAndUnresolvable || code == Pending
}

// IsError returns true if and only if "Status" is non-nil and its Code is "Error".
func (s *Status) IsError() bool {
	return s.Code() == Error
}

// AsError returns nil if the status is a success, a wait or a skip; otherwise returns an "error" object
// with a concatenated message on reasons of the Status.
func (s *Status) AsError() error {
	if s.IsSuccess() || s.IsWait() || s.IsSkip() {
		return nil
	}
	if s.err != nil {
		return s.err
	}
	return errors.New(s.Message())
}

// Equal checks equality of two statuses. This is useful for testing with
// cmp.Equal.
func (s *Status) Equal(x *Status) bool {
	if s == nil || x == nil {
		return s.IsSuccess() && x.IsSuccess()
	}
	if s.code != x.code {
		return false
	}
	if !cmp.Equal(s.err, x.err, cmpopts.EquateErrors()) {
		return false
	}
	if !cmp.Equal(s.reasons, x.reasons) {
		return false
	}
	return cmp.Equal(s.plugin, x.plugin)
}

func (s *Status) String() string {
	return s.Message()
}

// Clone clones the entire Status and returns a copy.
func (s *Status) Clone() *Status {
	return &Status{
		code:    s.code,
		reasons: slices.Clone(s.reasons),
		err:     s.err,
		plugin:  s.plugin,
	}
}

// NewStatus makes a Status out of the given arguments and returns its pointer.
func NewStatus(code Code, reasons ...string) *Status {
	s := &Status{
		code:    code,
		reasons: reasons,
	}
	return s
}

// AsStatus wraps an error in a Status.
func AsStatus(err error) *Status {
	if err == nil {
		return nil
	}
	return &Status{
		code: Error,
		err:  err,
	}
}

// NodeToStatusReader is a read-only interface of NodeToStatus passed to each PostFilter plugin.
type NodeToStatusReader interface {
	// Get returns the status for given nodeName.
	// If the node is not in the map, the AbsentNodesStatus is returned.
	Get(nodeName string) *Status
	// NodesForStatusCode returns a list of NodeInfos for the nodes that have a given status code.
	// It returns the NodeInfos for all matching nodes denoted by AbsentNodesStatus as well.
	NodesForStatusCode(nodeLister NodeInfoLister, code Code) ([]NodeInfo, error)
}

// NodeScoreList declares a list of nodes and their scores.
type NodeScoreList []NodeScore

// NodeScore is a struct with node name and score.
type NodeScore struct {
	Name  string
	Score int64
}

// NodePluginScores is a struct with node name and scores for that node.
type NodePluginScores struct {
	// Name is node name.
	Name string
	// RawScores holds Score() output for each active scoring plugin, before normalization is applied.
	RawScores []PluginScore
	// Scores is normalized weighted scores from plugins and extenders.
	Scores []PluginScore
	// TotalScore is the total score in Scores.
	TotalScore int64
	// Randomizer is used to provide randomness
	// when randomizing nodes within a common score.
	Randomizer int
}

// PluginScore is a struct with plugin/extender name and score.
type PluginScore struct {
	// Name is the name of plugin or extender.
	Name  string
	Score int64
}

// PlacementPluginScores stores scores for a given placement.
type PlacementPluginScores struct {
	// Placement is the placement info that can be used to identify a specific placement.
	Placement *Placement
	// Scores is scores from plugins and extenders.
	Scores []PluginScore
	// TotalScore is the total score in Scores.
	TotalScore int64
	// Randomizer is used to provide randomness
	// when randomizing placements within a common score.
	Randomizer int
}

const (
	// MaxNodeScore is the maximum score a Score plugin is expected to return.
	//
	// Deprecated: use MaxScore instead.
	MaxNodeScore int64 = MaxScore

	// MinNodeScore is the minimum score a Score plugin is expected to return.
	//
	// Deprecated: use MinScore instead.
	MinNodeScore int64 = MinScore

	// MaxScore is the maximum score a Score or PlacementScore plugin is expected to return.
	MaxScore int64 = 100

	// MinScore is the minimum score a Score or PlacementScore plugin is expected to return.
	MinScore int64 = 0

	// MaxTotalScore is the maximum total score.
	MaxTotalScore int64 = math.MaxInt64
)

type NominatingMode int

const (
	ModeNoop NominatingMode = iota
	ModeOverride
)

type NominatingInfo struct {
	NominatedNodeName string
	NominatingMode    NominatingMode
}

func (ni *NominatingInfo) Mode() NominatingMode {
	if ni == nil {
		return ModeNoop
	}
	return ni.NominatingMode
}

// WaitingPod represents a pod currently waiting in the permit phase.
type WaitingPod interface {
	// GetPod returns a reference to the waiting pod.
	GetPod() *v1.Pod
	// GetPendingPlugins returns a list of pending Permit plugin's name.
	GetPendingPlugins() []string
	// Allow declares the waiting pod is allowed to be scheduled by the plugin named as "pluginName".
	// If this is the last remaining plugin to allow, then a success signal is delivered
	// to unblock the pod.
	Allow(pluginName string)
	// Reject declares the waiting pod unschedulable.
	Reject(pluginName, msg string) bool
	// Preempt preempts the waiting pod. Compared to reject it does not mark the pod as unschedulable,
	// allowing it to be rescheduled.
	Preempt(pluginName, msg string) bool
}

// PodInPreBind represents a pod currently in preBind phase.
type PodInPreBind interface {
	// CancelPod cancels the context attached to a goroutine running binding cycle of this pod
	// if the pod is not marked as prebound.
	// Returns true if the cancel was successfully run.
	CancelPod(reason string) bool

	// MarkPrebound marks the pod as prebound, making it impossible to cancel the context of binding cycle
	// via PodInPreBind
	// Returns false if the context was already canceled.
	MarkPrebound() bool
}

// PreFilterResult wraps needed info for scheduler framework to act upon PreFilter phase.
type PreFilterResult struct {
	// The set of nodes that should be considered downstream; if nil then
	// all nodes are eligible.
	NodeNames sets.Set[string]
	// Scope optionally reports the SchedulingScope of the plugin for the pod being scheduled,
	// overriding the static scope returned by ScopedPlugin (or the ScopeGlobal default).
	// Plugins whose scope depends on the pod or on the cluster state set it in PreFilter.
	// Nil means the static scope applies. Scope does not restrict the nodes considered downstream
	// and is not preserved by Merge.
	Scope *SchedulingScope
}

// ScopeKind classifies how far from a candidate node another pod can be and still
// affect the feasibility of the pod being scheduled on that node.
type ScopeKind int

const (
	// ScopeGlobal means that a pod on any node in the cluster may affect feasibility on the candidate node.
	// It is the zero value, so pods and plugins that report no scope are treated conservatively.
	ScopeGlobal ScopeKind = iota
	// ScopeNodeLocal means that only pods on the candidate node itself may affect feasibility on it.
	ScopeNodeLocal
	// ScopeTopology means that only pods on the candidate node, or on nodes that have the same value
	// as the candidate node for at least one of the SchedulingScope.TopologyKeys labels,
	// may affect feasibility on it.
	ScopeTopology
)

// SchedulingScope describes how far the presence of another pod can affect the feasibility of a pod
// on a candidate node N: adding or removing a pod outside of the scope relative to N does not change
// the results of Filter, PreFilterExtensions and Reserve for the pod on N.
//
// The scope covers the constraints of the pod being scheduled and of the pods that already exist.
// It does not cover constraints carried by a pod that is added, such as the required pod
// anti-affinity of that pod matching the pod being scheduled: callers that add pods with such
// constraints must account for their domains separately.
//
// The scheduler uses scopes to skip work that cannot change a scheduling outcome, for example
// when reprieving preemption victims that are outside of the scope of every preemptor pod.
// The zero value is ScopeGlobal, which is always safe.
type SchedulingScope struct {
	// Kind is the kind of the scope.
	Kind ScopeKind
	// TopologyKeys are the node label keys that define the topology domains of a ScopeTopology scope.
	// It is set if and only if Kind is ScopeTopology. Scopes may share the set, so it must not be
	// modified once the scope is created.
	TopologyKeys sets.Set[string]
}

// NodeLocalScope returns a SchedulingScope of kind ScopeNodeLocal.
func NodeLocalScope() SchedulingScope {
	return SchedulingScope{Kind: ScopeNodeLocal}
}

// TopologyScope returns a SchedulingScope of kind ScopeTopology for the given node label keys.
// Without keys only the candidate node itself is in scope, so it returns NodeLocalScope().
func TopologyScope(keys ...string) SchedulingScope {
	if len(keys) == 0 {
		return NodeLocalScope()
	}
	return SchedulingScope{Kind: ScopeTopology, TopologyKeys: sets.New(keys...)}
}

// IsGlobal returns true if pods on any node may be in scope.
// Unknown kinds are treated as ScopeGlobal.
func (s SchedulingScope) IsGlobal() bool {
	return s.Kind != ScopeNodeLocal && s.Kind != ScopeTopology
}

// IsNodeLocal returns true if only pods on the candidate node are in scope.
func (s SchedulingScope) IsNodeLocal() bool {
	return s.Kind == ScopeNodeLocal
}

// Union returns the narrowest scope that contains both s and other: ScopeNodeLocal is the identity,
// ScopeGlobal absorbs any scope, and two ScopeTopology scopes merge their topology keys.
// It allocates only when both scopes are topology scopes and neither contains the keys of the other.
func (s SchedulingScope) Union(other SchedulingScope) SchedulingScope {
	switch {
	case s.IsGlobal() || other.IsGlobal():
		return SchedulingScope{}
	case s.IsNodeLocal():
		return other
	case other.IsNodeLocal():
		return s
	case s.TopologyKeys.IsSuperset(other.TopologyKeys):
		return s
	case other.TopologyKeys.IsSuperset(s.TopologyKeys):
		return other
	default:
		return SchedulingScope{Kind: ScopeTopology, TopologyKeys: s.TopologyKeys.Union(other.TopologyKeys)}
	}
}

func (p *PreFilterResult) AllNodes() bool {
	return p == nil || p.NodeNames == nil
}

func (p *PreFilterResult) Merge(in *PreFilterResult) *PreFilterResult {
	if p.AllNodes() && in.AllNodes() {
		return nil
	}

	r := PreFilterResult{}
	if p.AllNodes() {
		r.NodeNames = in.NodeNames.Clone()
		return &r
	}
	if in.AllNodes() {
		r.NodeNames = p.NodeNames.Clone()
		return &r
	}

	r.NodeNames = p.NodeNames.Intersection(in.NodeNames)
	return &r
}

// PostFilterResult wraps needed info for scheduler framework to act upon PostFilter phase.
type PostFilterResult struct {
	*NominatingInfo
}

// PreBindPreFlightResult wraps needed info for scheduler framework to act upon PreBindPreFlight phase.
type PreBindPreFlightResult struct {
	// AllowParallel indicates whether this plugin's PreBind method can be run
	// in parallel with other plugins during PreBind phase.
	// The scheduler groups consecutive plugins that return AllowParallel: true
	// and runs them in parallel.
	// A plugin that returns AllowParallel: false breaks the parallel group
	// and runs sequentially.
	// Note: skipped plugins are effectively ignored, but if a skipped plugin returns
	// AllowParallel: false, it still breaks the parallel group of adjacent plugins.
	AllowParallel bool
}

// Plugin is the parent type for all the scheduling framework plugins.
type Plugin interface {
	Name() string
}

// RelevancePlugin allows a scheduling plugin to declare whether it has been adapted
// to evaluate pods with a deferred in-place resize. When the
// InPlacePodVerticalScalingSchedulerPreemption feature is enabled, the framework
// skips plugins that don't implement this interface or return false from
// IsRelevantForPodResize when evaluating such pods.
type RelevancePlugin interface {
	Plugin
	// IsRelevantForPodResize reports whether this plugin is adapted to evaluate
	// pods with a deferred in-place resize. When it returns false, the framework
	// skips all of its extension points during the scheduling cycle and preemption,
	// and skips its PreEnqueue check. QueueSort, Sign and EnqueueExtensions are unaffected.
	// Reserve and Unreserve never run for a pod with a deferred resize, relevant or not.
	IsRelevantForPodResize() bool
}

// ScopedPlugin is an optional interface for Filter and Reserve plugins whose SchedulingScope
// is the same for every pod. A Filter or Reserve plugin that neither implements ScopedPlugin
// nor reports PreFilterResult.Scope is treated as ScopeGlobal for every pod it is active for.
// A plugin is not active for a pod when its PreFilter returned Skip, which means that its Filter,
// PreFilterExtensions and Reserve neither depend on nor affect other pods for that pod.
//
// By returning a scope, a plugin promises that for every pod, the results of its Filter,
// PreFilterExtensions and Reserve on a candidate node only depend on the pods within the
// returned scope relative to that node. A plugin returning ScopeNodeLocal must only read pods
// from the NodeInfo passed to Filter, never from other nodes. If such a plugin also has no
// PreFilterExtensions and does not implement ReservePlugin, the framework may run its Filter
// in a read-only probe (see PluginsRunner.RunNodeLocalProbeFilterPlugins).
type ScopedPlugin interface {
	Plugin
	// Scope returns the static SchedulingScope of the plugin.
	// The framework reads it once, when the framework is created.
	Scope() SchedulingScope
}

// PreEnqueuePlugin is an interface that must be implemented by "PreEnqueue" plugins.
// These plugins are called prior to adding Pods to activeQ or backoffQ.
// Note: an preEnqueue plugin is expected to be lightweight and efficient, so it's not expected to
// involve expensive calls like accessing external endpoints; otherwise it'd block other
// Pods' enqueuing in event handlers.
type PreEnqueuePlugin interface {
	Plugin
	// PreEnqueue is called prior to adding Pods to activeQ or backoffQ.
	// An unsuccessful status marks the pod as gated and moves it to unschedulableQ.
	// Gated pods are only re-evaluated on events registered by the gating plugin or wildcard events.
	PreEnqueue(ctx context.Context, p *v1.Pod) *Status
}

// LessFunc is the function to sort entity info
type LessFunc func(entity1, entity2 QueuedEntityInfo) bool

// QueueSortPlugin is an interface that must be implemented by "QueueSort" plugins.
// These plugins are used to sort entities in the scheduling queue. Only one queue sort
// plugin may be enabled at a time.
type QueueSortPlugin interface {
	Plugin
	// Less are used to sort entities in the scheduling queue.
	Less(QueuedEntityInfo, QueuedEntityInfo) bool
}

// EnqueueExtensions is an optional interface that plugins can implement to efficiently
// move unschedulable Pods in internal scheduling queues.
// In the scheduler, Pods can be unschedulable by PreEnqueue, PreFilter, Filter, Reserve, Permit and PlacementFeasible plugins,
// and Pods rejected by these plugins are requeued based on this extension point.
// Failures from other extension points are regarded as temporal errors (e.g., network failure),
// and the scheduler requeue Pods without this extension point - always requeue Pods to activeQ after backoff.
// This is because such temporal errors cannot be resolved by specific cluster events,
// and we have no choose but keep retrying scheduling until the failure is resolved.
//
// Plugins that make pod unschedulable (PreEnqueue, PreFilter, Filter, Reserve, Permit and PlacementFeasible plugins) must implement this interface,
// otherwise the default implementation will be used, which is less efficient in requeueing Pods rejected by the plugin.
//
// Also, if EventsToRegister returns an empty list, that means the Pods failed by the plugin are not requeued by any events,
// which doesn't make sense in most cases (very likely misuse)
// since the pods rejected by the plugin could be stuck in the unschedulable pod pool forever.
//
// If plugins other than above extension points support this interface, they are just ignored.
type EnqueueExtensions interface {
	Plugin
	// EventsToRegister returns a series of possible events that may cause a Pod
	// failed by this plugin schedulable. Each event has a callback function that
	// filters out events to reduce useless retry of Pod's scheduling.
	// The events will be registered when instantiating the internal scheduling queue,
	// and leveraged to build event handlers dynamically.
	// When it returns an error, the scheduler fails to start.
	// Note: the returned list needs to be determined at a startup,
	// and the scheduler only evaluates it once during start up.
	// Do not change the result during runtime, for example, based on the cluster's state etc.
	//
	// Appropriate implementation of this function will make Pod's re-scheduling accurate and performant.
	EventsToRegister(context.Context) ([]ClusterEventWithHint, error)
}

// PreFilterExtensions is an interface that is included in plugins that allow specifying
// callbacks to make incremental updates to its supposedly pre-calculated
// state.
// Note: In some contexts (e.g., preemption), the passed NodeInfo might be a shared, non-snapshotted
// instance (especially for remote nodes affected by cross-node victims). Implementations
// must treat the nodeInfo parameter as read-only and must NOT mutate it (e.g., by calling
// RemovePod or AddPodInfo). Additionally, plugins that read NodeInfo directly during Filter
// (rather than CycleState) will observe stale state for those remote nodes.
type PreFilterExtensions interface {
	// AddPod is called by the framework while trying to evaluate the impact
	// of adding podToAdd to the node while scheduling podToSchedule.
	AddPod(ctx context.Context, state CycleState, podToSchedule *v1.Pod, podInfoToAdd PodInfo, nodeInfo NodeInfo) *Status
	// RemovePod is called by the framework while trying to evaluate the impact
	// of removing podToRemove from the node while scheduling podToSchedule.
	RemovePod(ctx context.Context, state CycleState, podToSchedule *v1.Pod, podInfoToRemove PodInfo, nodeInfo NodeInfo) *Status
}

// PreFilterPlugin is an interface that must be implemented by "PreFilter" plugins.
// These plugins are called at the beginning of the scheduling cycle. Plugins that implement PreFilterPlugin should
// also implement SignPlugin to enable batching optimizations.
type PreFilterPlugin interface {
	Plugin
	// PreFilter is called at the beginning of the scheduling cycle. All PreFilter
	// plugins must return success or the pod will be rejected. PreFilter could optionally
	// return a PreFilterResult to influence which nodes to evaluate downstream. This is useful
	// for cases where it is possible to determine the subset of nodes to process in O(1) time.
	// When PreFilterResult filters out some Nodes, the framework considers Nodes that are filtered out as getting "UnschedulableAndUnresolvable".
	// i.e., those Nodes will be out of the candidates of the preemption.
	//
	// When it returns Skip status, returned PreFilterResult and other fields in status are just ignored,
	// and coupled Filter plugin/PreFilterExtensions() will be skipped in this scheduling cycle.
	PreFilter(ctx context.Context, state CycleState, p *v1.Pod, nodes []NodeInfo) (*PreFilterResult, *Status)
	// PreFilterExtensions returns a PreFilterExtensions interface if the plugin implements one,
	// or nil if it does not. A Pre-filter plugin can provide extensions to incrementally
	// modify its pre-processed info. The framework guarantees that the extensions
	// AddPod/RemovePod will only be called after PreFilter, possibly on a cloned
	// CycleState, and may call those functions more than once before calling
	// Filter again on a specific node.
	PreFilterExtensions() PreFilterExtensions
}

// FilterPlugin is an interface for Filter plugins. These plugins are called at the
// filter extension point for filtering out hosts that cannot run a pod.
// This concept used to be called 'predicate' in the original scheduler.
// These plugins should return "Success", "Unschedulable" or "Error" in Status.code.
// However, the scheduler accepts other valid codes as well.
// Anything other than "Success" will lead to exclusion of the given host from
// running the pod. Plugins that implement FilterPlugin should
// also implement SignPlugin to enable batching optimizations.
type FilterPlugin interface {
	Plugin
	// Filter is called by the scheduling framework.
	// All FilterPlugins should return "Success" to declare that
	// the given node fits the pod. If Filter doesn't return "Success",
	// it will return "Unschedulable", "UnschedulableAndUnresolvable" or "Error".
	//
	// "Error" aborts pod scheduling and puts the pod into the backoff queue.
	//
	// For the node being evaluated, Filter plugins should look at the passed
	// nodeInfo reference for this particular node's information (e.g., pods
	// considered to be running on the node) instead of looking it up in the
	// NodeInfoSnapshot because we don't guarantee that they will be the same.
	// For example, during preemption, we may pass a copy of the original
	// nodeInfo object that has some pods removed from it to evaluate the
	// possibility of preempting them to schedule the target pod.
	//
	// Plugins are encouraged to check the context for cancellation.
	// Once canceled, they should return as soon as possible with
	// an UnschedulableAndUnresolvable status that includes the
	// `context.Cause(ctx)` error explanation. For example, the
	// context gets canceled when a sufficient number of suitable
	// nodes have been found and searching for more isn't necessary
	// anymore.
	Filter(ctx context.Context, state CycleState, pod *v1.Pod, nodeInfo NodeInfo) *Status
}

// PostFilterPlugin is an interface for "PostFilter" plugins. These plugins are called
// after a pod cannot be scheduled.
type PostFilterPlugin interface {
	Plugin
	// PostFilter is called by the scheduling framework
	// when the scheduling cycle failed at PreFilter or Filter by Unschedulable or UnschedulableAndUnresolvable.
	// NodeToStatusReader has statuses that each Node got in PreFilter or Filter phase.
	//
	// If you're implementing a custom preemption with PostFilter, ignoring Nodes with UnschedulableAndUnresolvable is the responsibility of your plugin,
	// meaning NodeToStatusReader could have Nodes with UnschedulableAndUnresolvable
	// and the scheduling framework does call PostFilter plugins even when all Nodes in NodeToStatusReader are UnschedulableAndUnresolvable.
	//
	// A PostFilter plugin should return one of the following statuses:
	// - Unschedulable: the plugin gets executed successfully but the pod cannot be made schedulable.
	// - Success: the plugin gets executed successfully and the pod can be made schedulable.
	// - Error: the plugin aborts due to some internal error.
	//
	// Informational plugins should be configured ahead of other ones, and always return Unschedulable status.
	// Optionally, a non-nil PostFilterResult may be returned along with a Success status. For example,
	// a preemption plugin may choose to return nominatedNodeName, so that framework can reuse that to update the
	// preemptor pod's .spec.status.nominatedNodeName field.
	PostFilter(ctx context.Context, state CycleState, pod *v1.Pod, filteredNodeStatusMap NodeToStatusReader) (*PostFilterResult, *Status)
}

// PodGroupSchedulingFunc is a function that will be run to check feasibility of a pod group scheduling.
// Callers should pass a fresh PodGroupCycleState from Handle.NewPodGroupCycleState() (or nil when no
// pre-populated state is needed) rather than the outer cycle's PodGroupCycleState so inner per-pod
// plugins do not overwrite state from the initial cycle.
type PodGroupSchedulingFunc func(ctx context.Context, state PodGroupCycleState) (*PodGroupAssignments, *Status)

// PodGroupPostFilterResult stores information about nominated nodes for a pod group.
type PodGroupPostFilterResult struct {
	// NominatingInfos maps pods in the pod group to their nominated node info.
	// When PodGroupPostFilter returns Success, pods absent from NominatingInfos (or mapped to nil,
	// including when PodGroupPostFilterResult itself is nil) have their existing nomination cleared;
	// plugins can specify ModeNoop to leave a pod's existing nomination unchanged.
	NominatingInfos map[types.NamespacedName]*NominatingInfo
}

// PodGroupPostFilterPlugin is an interface for "PodGroupPostFilter" plugins. These plugins are called
// after a PodGroup cannot be scheduled.
type PodGroupPostFilterPlugin interface {
	Plugin

	// PodGroupPostFilter is called by the scheduling framework
	// when the pod group scheduling cycle failed.
	//
	//
	// A PodGroupPostFilter plugin should return one of the following statuses:
	// - Unschedulable: the plugin gets executed successfully but the PodGroup cannot be made schedulable.
	// - UnschedulableAndUnresolvable: the plugin gets executed successfully but the PodGroup cannot be made schedulable,
	//   and other PodGroupPostFilter plugins cannot make the group schedulable so evaluation of subsequent plugins is skipped.
	// - Success: the plugin gets executed successfully, the PodGroup can be made schedulable and evaluation of subsequent plugins is skipped.
	// - Error: the plugin aborts due to some internal error.
	PodGroupPostFilter(ctx context.Context, state PodGroupCycleState, pgInfo PodGroupInfo, pgSchedulingFunc PodGroupSchedulingFunc) (*PodGroupPostFilterResult, *Status)
}

// PreScorePlugin is an interface for "PreScore" plugin. PreScore is an
// informational extension point. Plugins will be called with a list of nodes
// that passed the filtering phase. A plugin may use this data to update internal
// state or to generate logs/metrics. Plugins that implement PreScorePlugin should
// also implement SignPlugin to enable batching optimizations.
type PreScorePlugin interface {
	Plugin
	// PreScore is called by the scheduling framework after a list of nodes
	// passed the filtering phase. All prescore plugins must return success or
	// the pod will be rejected
	// When it returns Skip status, other fields in status are just ignored,
	// and coupled Score plugin will be skipped in this scheduling cycle.
	PreScore(ctx context.Context, state CycleState, pod *v1.Pod, nodes []NodeInfo) *Status
}

// ScoreExtensions is an interface for Score extended functionality.
type ScoreExtensions interface {
	// NormalizeScore is called for all node scores produced by the same plugin's "Score"
	// method. A successful run of NormalizeScore will update the scores list and return
	// a success status.
	NormalizeScore(ctx context.Context, state CycleState, p *v1.Pod, scores NodeScoreList) *Status
}

// ScorePlugin is an interface that must be implemented by "Score" plugins to rank
// nodes that passed the filtering phase. Plugins that implement ScorePlugin should
// also implement SignPlugin to enable batching optimizations.
type ScorePlugin interface {
	Plugin
	// Score is called on each filtered node. It must return success and an integer
	// indicating the rank of the node. All scoring plugins must return success or
	// the pod will be rejected.
	Score(ctx context.Context, state CycleState, p *v1.Pod, nodeInfo NodeInfo) (int64, *Status)

	// ScoreExtensions returns a ScoreExtensions interface if it implements one, or nil if does not.
	ScoreExtensions() ScoreExtensions
}

// ReservePlugin is an interface for plugins with Reserve and Unreserve
// methods. These are meant to update the state of the plugin. This concept
// used to be called 'assume' in the original scheduler. These plugins should
// return only Success or Error in Status.code. However, the scheduler accepts
// other valid codes as well. Anything other than Success will lead to
// rejection of the pod.
type ReservePlugin interface {
	Plugin
	// Reserve is called by the scheduling framework when the scheduler cache is
	// updated. If this method returns a failed Status, the scheduler will call
	// the Unreserve method for all enabled ReservePlugins.
	Reserve(ctx context.Context, state CycleState, p *v1.Pod, nodeName string) *Status
	// Unreserve is called by the scheduling framework when a reserved pod was
	// rejected, an error occurred during reservation of subsequent plugins, or
	// in a later phase. The Unreserve method implementation must be idempotent
	// and may be called by the scheduler even if the corresponding Reserve
	// method for the same plugin was not called.
	Unreserve(ctx context.Context, state CycleState, p *v1.Pod, nodeName string)
}

// PreBindPlugin is an interface that must be implemented by "PreBind" plugins.
// These plugins are called before a pod being scheduled.
type PreBindPlugin interface {
	Plugin
	// PreBindPreFlight is called before PreBind, and the plugin is supposed to return two values:
	// - PreBindPreFlightResult (nil is valid, and means results with the zero values on all fields).
	// - Success, Skip, or Error status.
	// If it returns Success, it means this PreBind plugin will handle this pod.
	// If it returns Skip, it means this PreBind plugin has nothing to do with the pod, and PreBind will be skipped.
	// This function should be lightweight, and shouldn't do any actual operation, e.g., creating a volume etc.
	PreBindPreFlight(ctx context.Context, state CycleState, p *v1.Pod, nodeName string) (*PreBindPreFlightResult, *Status)

	// PreBind is called before binding a pod. All prebind plugins must return
	// success or the pod will be rejected and won't be sent for binding.
	PreBind(ctx context.Context, state CycleState, p *v1.Pod, nodeName string) *Status
}

// PostBindPlugin is an interface that must be implemented by "PostBind" plugins.
// These plugins are called after a pod is successfully bound to a node.
type PostBindPlugin interface {
	Plugin
	// PostBind is called after a pod is successfully bound. These plugins are
	// informational. A common application of this extension point is for cleaning
	// up. If a plugin needs to clean-up its state after a pod is scheduled and
	// bound, PostBind is the extension point that it should register.
	PostBind(ctx context.Context, state CycleState, p *v1.Pod, nodeName string)
}

// PermitPlugin is an interface that must be implemented by "Permit" plugins.
// These plugins are called before a pod is bound to a node.
type PermitPlugin interface {
	Plugin
	// Permit is called before binding a pod (and before prebind plugins). Permit
	// plugins are used to prevent or delay the binding of a Pod. A permit plugin
	// must return success or wait with timeout duration, or the pod will be rejected.
	// The pod will also be rejected if the wait timeout or the pod is rejected while
	// waiting. Note that if the plugin returns "wait", the framework will wait only
	// after running the remaining plugins given that no other plugin rejects the pod.
	Permit(ctx context.Context, state CycleState, p *v1.Pod, nodeName string) (*Status, time.Duration)
}

// BindPlugin is an interface that must be implemented by "Bind" plugins. Bind
// plugins are used to bind a pod to a Node.
type BindPlugin interface {
	Plugin
	// Bind plugins will not be called until all pre-bind plugins have completed. Each
	// bind plugin is called in the configured order. A bind plugin may choose whether
	// or not to handle the given Pod. If a bind plugin chooses to handle a Pod, the
	// remaining bind plugins are skipped. When a bind plugin does not handle a pod,
	// it must return Skip in its Status code. If a bind plugin returns an Error, the
	// pod is rejected and will not be bound.
	Bind(ctx context.Context, state CycleState, p *v1.Pod, nodeName string) *Status
}

// A portion of a pod signature. The sign fragments from all plugins are combined
// together to create a unified signature.
type SignFragment struct {
	// Pod signature fragments are identified by a key, i.e., fragments with the same key
	// should contain the same value for the same pod. Plugin authors can return the same SignFragment
	// from multiple plugins, the framework just ignores duplicates. This allows plugins to share signers easily.
	//
	// Fragment names can be found in k8s.io/kube-scheduler/framework/signers.go. New fragment names for
	// in-tree plugins should be added there, and custom plugins can also use them.
	// Simple SignFragments which return a field should have names that follow the field name they return.
	// So a SignFragment that returns NodeName would have the key:
	//
	//	"v1.Pod.Spec.NodeName"
	//
	// If a SignFragment does some processing on the resource, its name should include the path to the base of the state it uses,
	// and then suffix this with a descriptive function name followed by (). So, for example, a SignFragment that only returns
	// Ephemeral volumes might use the key:
	//
	//	"v1.Pod.Volumes.EphemeralVolumes()"
	Key string

	// The value of a SignFragment must be a json-marshallable object. Remember that we need to compare these across pods, so
	// plugins should ensure that lists where order doesn't matter are sorted, for example.
	Value any
}

// The signature for a given pod after all of the results from plugins are consolidated.
type PodSignature []byte

// SignPlugin is an interface that should be implemented by plugins that either filter or score
// pods to enable batching and gang scheduling optimizations.
// Each plugin returns SignFragments used to build a single signature per pod entering the scheduling cycle,
// and the scheduler uses signatures to determine whether it can use a cached scheduling result, or needs to
// recompute the prioritized nodes.
//
// If an enabled plugin that does Scoring, Prescoring, Filtering or Prefiltering does not implement this interface we will turn off batching for all pods.
type SignPlugin interface {
	Plugin
	// SignPod returns SignFragments for use in batching. This is called at every scheduling cycle
	// and is used to construct a signature builder used for pods. (KEP-5598).
	//
	// The sign fragments from all the plugins are combined to create a single signature. Only one fragment
	// with a given key will be included.
	//
	// Status means:
	//   - Success: the signer can sign the pod, accompanied by a set of signature fragments to be included.
	//   - Unschedulable: the signer refuses to sign the pod, meaning the pod is not eligible for opportunistic batching optimization.
	//   - Error: the signer hits something _unexpected_ and cannot build sign(s). A framework runtime just
	//     proceeds with scheduling this pod without opportunistic batching optimization like Unschedulable,
	//     but just report errors to logs.
	SignPod(ctx context.Context, pod *v1.Pod) ([]SignFragment, *Status)
}

// GeneratePlacementsResult represents the result of the PlacementGeneratePlugin.
type GeneratePlacementsResult struct {
	// Placements is the set of placements that the plugin wants to partition the resources into.
	// The partitions can overlap.
	//
	// To represent no valid partitions, set the array to nil or empty.
	Placements []*Placement
}

// PlacementGeneratePlugin is an interface for plugins that generate candidate Placements.
type PlacementGeneratePlugin interface {
	Plugin

	// GeneratePlacements generates a list of potential Placements for the given PodGroup within the parent placement.
	// Each Placement represents a candidate set of resources, e.g., nodes matching a selector.
	// The scheduler may shuffle and evaluate only a subset of the returned Placements, so plugins
	// must not rely on their order.
	//
	// A plugin can attach per-placement data by calling state.PlacementState(placement).Write
	// and returning that same placement pointer. When multiple PlacementGenerate plugins
	// constrain the input, the framework intersects their placements and combines the attached
	// state. Returning parentPlacement unchanged as the only placement imposes no constraints,
	// and state attached through PlacementState(parentPlacement) is ignored. Use PodGroupCycleState
	// for group-wide data instead. During placement evaluation, pod scheduling reads the combined
	// state from CycleState.GetPlacementCycleState, and PlacementFeasible and ScorePlacement
	// receive it directly.
	GeneratePlacements(ctx context.Context, state PodGroupCycleState, podGroup PodGroupInfo, parentPlacement *Placement) (*GeneratePlacementsResult, *Status)
}

// PlacementScore stores result of a placement score plugin to be later used for normalization.
type PlacementScore struct {
	// Placement is the placement for which the score was computed
	Placement *Placement
	// Score is the score for a given placement, which is used to rank the placements and pick the best one.
	Score int64
}

// PlacementScoreExtensions is an interface for PlacementScore extended functionality.
type PlacementScoreExtensions interface {
	// NormalizePlacementScore is called for all placement scores produced by the same plugin's "ScorePlacement"
	// method. A successful run of NormalizePlacementScore will update the scores list and return
	// a success status.
	NormalizePlacementScore(ctx context.Context, state PodGroupCycleState, podGroup PodGroupInfo, placementScores []PlacementScore) *Status
}

// PlacementScorePlugin is an interface for plugins that score feasible Placements.
type PlacementScorePlugin interface {
	Plugin

	// ScorePlacement calculates a score for a given Placement.
	// This function is called only for Placements that have been deemed feasible for the sufficient number of pods in the PodGroup scheduling cycle.
	// The PodGroupAssignments indicates the node assigned to each pod within this Placement.
	// The state is scoped to the Placement being scored and can be used to access the owning PodGroup cycle state.
	// The returned score is a int64 with higher scores generally indicating more preferable Placements.
	// Plugins can implement various scoring strategies, such as bin packing to minimize resource fragmentation.
	ScorePlacement(ctx context.Context, state PlacementCycleState, podGroup PodGroupInfo, placement *PodGroupAssignments) (int64, *Status)

	// PlacementScoreExtensions returns a PlacementScoreExtensions interface if it implements one, or nil if does not.
	PlacementScoreExtensions() PlacementScoreExtensions
}

// PlacementFeasiblePlugin is an interface for plugins that are called after each pod in a pod group is evaluated.
// It is used to determine if a pod group is schedulable, may become schedulable or will not become schedulable regardless of the scheduling result of the remaining pods in the pod group.
type PlacementFeasiblePlugin interface {
	Plugin

	// PlacementFeasible is called after each pod in a pod group is evaluated.
	// placementProgress contains information that plugins might additionally need when determining whether pod group scheduling placement is feasible.
	// Return Wait status if the pod group cannot be scheduled in the current partially evaluated placement, but may become schedulable once more pods are evaluated.
	// Return Unschedulable status if the pod group cannot be scheduled in the current placement.
	// The scheduler will give up this placement and won't even evaluate remaining pods. The placement will remain eligible for preemption.
	// Return Success status if the pod group can be scheduled in the current partially evaluated placement.
	// After returning Success, the plugin should keep returning Success for the remaining pods.
	PlacementFeasible(ctx context.Context, placementCycleState PlacementCycleState, podGroupInfo PodGroupInfo, placementProgress PlacementProgress) *Status
}

// PlacementProgress contains information that plugins implementing the PlacementFeasiblePlugin
// can use when determining whether pod group scheduling placement is feasible.
// It contains information about the children evaluation progress for the current pod group placement.
type PlacementProgress struct {
	// Remaining is the number of children that have not been evaluated yet in the current scheduling cycle. For pod groups, this is the number of unscheduled pods.
	Remaining int
	// Scheduled is the number of children scheduled so far in the current pod group scheduling cycle
	// for a particular (composite) pod group and placement. For a pod group the field includes the pods that are assigned
	// or assumed in the current PodGroup scheduling cycle.
	Scheduled int
	// Unschedulable is the number of children evaluated as unschedulable so far in the current pod group scheduling cycle
	// for a particular (composite) pod group and placement.
	Unschedulable int
}

// Handle provides data and some tools that plugins can use. It is
// passed to the plugin factories at the time of plugin initialization. Plugins
// must store and use this handle to call framework functions.
type Handle interface {
	// PodNominator abstracts operations to maintain nominated Pods.
	PodNominator
	// PluginsRunner abstracts operations to run some plugins.
	PluginsRunner
	// PodActivator abstracts operations in the scheduling queue.
	PodActivator
	// SnapshotSharedLister returns listers from the latest NodeInfo Snapshot. The snapshot
	// is taken at the beginning of a scheduling cycle and remains unchanged until
	// a pod finishes "Permit" point.
	//
	// It should be used only during scheduling cycle:
	// - There is no guarantee that the information remains unchanged in the binding phase of scheduling.
	//   So, plugins shouldn't use it in the binding cycle (pre-bind/bind/post-bind/un-reserve plugin)
	//   otherwise, a concurrent read/write error might occur.
	// - There is no guarantee that the information is always up-to-date.
	//   So, plugins shouldn't use it in QueueingHint and PreEnqueue
	//   otherwise, they might make a decision based on stale information.
	//
	// Instead, they should use the resources getting from Informer created from SharedInformerFactory().
	SnapshotSharedLister() SharedLister

	// MutableSnapshotSharedLister returns a lister that supports mutating the snapshot.
	// It extends SharedLister interface.
	// Only PodGroupPostFilter extension point can use this.
	MutableSnapshotSharedLister() MutableSnapshotSharedLister

	// NewPodGroupCycleState returns a fresh, empty PodGroupCycleState that can be populated
	// and passed to PodGroupSchedulingFunc during PodGroupPostFilter evaluation.
	NewPodGroupCycleState() PodGroupCycleState

	// IterateOverWaitingPods acquires a read lock and iterates over the WaitingPods map.
	IterateOverWaitingPods(callback func(WaitingPod))

	// GetWaitingPod returns a waiting pod given its UID.
	GetWaitingPod(uid types.UID) WaitingPod

	// RejectWaitingPod rejects a waiting pod given its UID.
	// The return value indicates if the pod is waiting or not.
	RejectWaitingPod(uid types.UID) bool

	// AddPodInPreBind adds a pod to the pods in preBind list.
	AddPodInPreBind(uid types.UID, cancel context.CancelCauseFunc)

	// GetPodInPreBind returns a pod that is in the binding cycle but before it is bound given its UID.
	GetPodInPreBind(uid types.UID) PodInPreBind

	// RemovePodInPreBind removes a pod from the pods in preBind list.
	RemovePodInPreBind(uid types.UID)

	// ClientSet returns a kubernetes clientSet.
	ClientSet() clientset.Interface

	// KubeConfig returns the raw kube config.
	KubeConfig() *restclient.Config

	// EventRecorder returns an event recorder.
	EventRecorder() events.EventRecorderLogger

	SharedInformerFactory() informers.SharedInformerFactory

	// SharedDRAManager can be used to obtain DRA objects, and track modifications to them in-memory - mainly by the DRA plugin.
	// A non-default implementation can be plugged into the framework to simulate the state of DRA objects.
	SharedDRAManager() SharedDRAManager

	// SharedCSIManager can be used to obtain CSINode objects, and track changes to them in-memory.
	// A non-default implementation can be plugged into the framework to simulate the state of CSINode objects.
	SharedCSIManager() CSIManager

	// RunFilterPluginsWithNominatedPods runs the set of configured filter plugins for nominated pod on the given node.
	RunFilterPluginsWithNominatedPods(ctx context.Context, state CycleState, pod *v1.Pod, info NodeInfo) *Status

	// Extenders returns registered scheduler extenders.
	Extenders() []Extender

	// Parallelizer returns a parallelizer holding parallelism for scheduler.
	Parallelizer() Parallelizer

	// APIDispatcher returns a APIDispatcher that can be used to dispatch API calls directly.
	// This is non-nil if the SchedulerAsyncAPICalls feature gate is enabled.
	APIDispatcher() APIDispatcher

	// APICacher returns an APICacher that coordinates API calls with the scheduler's internal cache.
	// Use this to ensure the scheduler's view of the cluster remains consistent.
	// This is non-nil if the SchedulerAsyncAPICalls feature gate is enabled.
	APICacher() APICacher

	// ProfileName returns the profile name associated to a profile.
	ProfileName() string

	// PodGroupManager provides an interface for runtime information about pod groups from scheduler's cache.
	PodGroupManager() PodGroupManager

	// SharedPodGroupHierarchyTracker returns the PodGroupHierarchyTracker of the framework.
	SharedPodGroupHierarchyTracker() PodGroupHierarchyTracker

	// SignPod creates a PodSignature for a pod.
	SignPod(ctx context.Context, pod *v1.Pod) PodSignature

	// PreemptionManager returns PreemptionManager that can be used to customize preemption logic.
	PreemptionManager() PreemptionManager
}

// PreemptionManager is an interface that allows customization of the preemption logic.
type PreemptionManager interface {
	// GenerateVictims generates candidate victims for the PodGroup preemption in order from most to least preferred for preemption.
	// The preemption algorithm attempts to reprieve victims in reverse order, from last to first.
	// The preemption algorithm will pass through unsuccessful status to the caller.
	GenerateVictims(ctx context.Context, pgInfo PodGroupInfo) ([]PreemptionVictim, *Status)

	// CompareVictimSets compares the preemption cost of two sets of victims when ranking
	// candidate nodes during PodGroup preemption evaluation.
	// Each set contains the deduplicated subset of victims from [PreemptionManager.GenerateVictims]
	// that have at least one pod on a candidate node and have not yet been condemned by earlier
	// pods in the PodGroup, ordered in reverse of [PreemptionManager.GenerateVictims]
	// (from least preferred to most preferred for preemption).
	// Implementations must not mutate set1 or set2, and may assume that the provided
	// PreemptionVictims have the same underlying type as returned by [PreemptionManager.GenerateVictims].
	// Returns < 0 if set1 is more preferred to preempt than set2,
	// > 0 if set1 is less preferred to preempt than set2,
	// and 0 if both sets have equal preemption preference.
	CompareVictimSets(ctx context.Context, set1, set2 []PreemptionVictim) int

	// Executor returns a [PreemptionExecutor] that can be used to actuate preemption or check preemption status.
	Executor() PreemptionExecutor

	// NewReprieveFilter returns a [ReprieveFilter] that can be used to filter out reprieve candidates.
	// It is called once per preemption evaluation pass after allVictims are removed from the snapshot,
	// and the returned instance is used for the duration of that single reprieve pass and then discarded.
	// Stateful implementations must return a fresh instance on each call.
	// allVictims contains all victims returned by [PreemptionManager.GenerateVictims] to initialize the filter's state.
	// The result should be non-nil, otherwise the preemption algorithm will abort evaluation without actuating preemption
	// and return error status to the caller.
	NewReprieveFilter(ctx context.Context, allVictims []PreemptionVictim) ReprieveFilter
}

// ReprieveFilter controls whether candidate preemption victims can be reprieved during preemption evaluation,
// before any victim eviction is actuated.
type ReprieveFilter interface {
	// ShouldAttemptReprieval is called before restoring the victim and running the fit check for the preemptor.
	// If an error is returned, the preemption algorithm will abort evaluation without actuating preemption,
	// and pass the error status to the caller.
	ShouldAttemptReprieval(ctx context.Context, victim PreemptionVictim) (bool, error)

	// OnVictimReprieved is called on successful victim reprieval.
	// Stateful implementations can use this function to track the currently active victims.
	// If an error is returned, the preemption algorithm will abort evaluation without actuating preemption,
	// and pass the error status to the caller.
	OnVictimReprieved(ctx context.Context, victim PreemptionVictim) error
}

// PreemptionVictim represents a preemption unit that abstracts individual Pods and PodGroups,
// ensuring that atomic entities are treated as a single unit during eviction.
// Implementations must be comparable at runtime so they can be used as map/set keys
// (for example, pointer types), and distinct victim units must not compare equal.
// [PreemptionManager] implementations may also assert their own concrete type to access
// additional properties beyond this interface.
type PreemptionVictim interface {
	// Pods returns the list of all Pods that belong to this preemption unit.
	// Evicting this unit implies evicting all Pods in this list.
	Pods() []PodInfo

	// NumPDBViolations returns the number of PDB violations that evicting this victim would cause.
	// Outside of [PreemptionManager] (which may use it when ordering or comparing victims),
	// this value is only used to report metrics for the selected victims.
	NumPDBViolations() int

	// Type returns the type of the preemption unit.
	// Outside of [PreemptionManager] (which may use it when ordering or comparing victims),
	// this value is only used to report metrics for the selected victims.
	Type() EntityKeyType
}

// PreemptionExecutor is an interface that provides preemption actuation and tracking operations.
type PreemptionExecutor interface {
	// IsPodRunningPreemption returns true if the pod is currently triggering preemption asynchronously.
	IsPodRunningPreemption(podUID types.UID) bool
	// IsPodGroupRunningPreemption returns true if the pod group is currently triggering preemption asynchronously.
	IsPodGroupRunningPreemption(podGroupUID types.UID) bool
	// IsPodGroupWaitingForVictims returns true if the pod group is currently waiting for victims to be removed.
	// This function is called within snapshot context.
	IsPodGroupWaitingForVictims(pgInfo PodGroupInfo) bool
	// ActuatePodPreemption actuates preemption for a single pod given the selected candidate.
	ActuatePodPreemption(ctx context.Context, candidate PreemptionCandidate, pod *v1.Pod, pluginName string) *Status
	// ActuatePodGroupPreemption actuates preemption for a pod group given the selected candidate.
	ActuatePodGroupPreemption(ctx context.Context, candidate PreemptionCandidate, pgInfo PodGroupInfo, pluginName string) *Status
}

// PreemptionCandidate represents the final set of victims that should be evicted for the preemptor to fit the node.
type PreemptionCandidate interface {
	// Victims wraps a list of to-be-preempted Pods and the number of PDB violations.
	Victims() *extenderv1.Victims
	// Name returns the target node name (or "cluster" for pod group preemption) where the preemptor gets nominated to run.
	Name() string
	// NumDisruptionsByVictimType returns the number of preemption units to be evicted, keyed by
	// unit type (see PreemptionVictim.Type).
	// This value is used for metrics and doesn't impact victim actuation.
	NumDisruptionsByVictimType() map[EntityKeyType]int
	// Nodes returns a list of nodes where the preemptor pods get nominated to run.
	// For a single pod preemption it's equal Name but for pod group preemption
	// it contains a set of nodes for all preemptor pods.
	Nodes() []string
}

// Parallelizer helps run scheduling operations in parallel chunks where possible, to improve performance and CPU utilization.
type Parallelizer interface {
	// Until executes the given func doWorkPiece in parallel chunks, if applicable. Max number of chunks is param pieces.
	Until(ctx context.Context, pieces int, doWorkPiece workqueue.DoWorkPieceFunc, operation string)
}

// PodActivator abstracts operations in the scheduling queue.
type PodActivator interface {
	// Activate moves the given pods to activeQ.
	// If a pod isn't found in unschedulableEntities or backoffQ and it's in-flight,
	// the wildcard event is registered so that the pod will be requeued when it comes back.
	// But, if a pod isn't found in unschedulableEntities or backoffQ and it's not in-flight (i.e., completely unknown pod),
	// Activate would ignore the pod.
	Activate(logger klog.Logger, pods map[string]*v1.Pod)
}

// PodNominator abstracts operations to maintain nominated Pods.
type PodNominator interface {
	// AddNominatedPod adds the given pod to the nominator or
	// updates it if it already exists.
	AddNominatedPod(logger klog.Logger, pod PodInfo, nominatingInfo *NominatingInfo)
	// DeleteNominatedPodIfExists deletes nominatedPod from internal cache. It's a no-op if it doesn't exist.
	DeleteNominatedPodIfExists(pod *v1.Pod)
	// UpdateNominatedPod updates the <oldPod> with <newPod>.
	UpdateNominatedPod(logger klog.Logger, oldPod *v1.Pod, newPodInfo PodInfo)
	// NominatedPodsForNode returns nominatedPods on the given node.
	NominatedPodsForNode(logger klog.Logger, nodeName string) []PodInfo
}

// PluginsRunner abstracts operations to run some plugins.
// This is used by preemption PostFilter plugins when evaluating the feasibility of
// scheduling the pod on nodes when certain running pods get evicted.
type PluginsRunner interface {
	// RunPreScorePlugins runs the set of configured PreScore plugins. If any
	// of these plugins returns any status other than "Success", the given pod is rejected.
	RunPreScorePlugins(context.Context, CycleState, *v1.Pod, []NodeInfo) *Status
	// RunScorePlugins runs the set of configured scoring plugins.
	// It returns a list that stores scores from each plugin and total score for each Node.
	// It also returns *Status, which is set to non-success if any of the plugins returns
	// a non-success status.
	RunScorePlugins(context.Context, CycleState, *v1.Pod, []NodeInfo) ([]NodePluginScores, *Status)
	// RunFilterPlugins runs the set of configured Filter plugins for pod on
	// the given node. Note that for the node being evaluated, the passed nodeInfo
	// reference could be different from the one in NodeInfoSnapshot map (e.g., pods
	// considered to be running on the node could be different). For example, during
	// preemption, we may pass a copy of the original nodeInfo object that has some pods
	// removed from it to evaluate the possibility of preempting them to
	// schedule the target pod.
	RunFilterPlugins(context.Context, CycleState, *v1.Pod, NodeInfo) *Status
	// RunPreFilterExtensionAddPod calls the AddPod interface for the set of configured
	// PreFilter plugins. It returns directly if any of the plugins return any
	// status other than Success.
	RunPreFilterExtensionAddPod(ctx context.Context, state CycleState, podToSchedule *v1.Pod, podInfoToAdd PodInfo, nodeInfo NodeInfo) *Status
	// RunPreFilterExtensionRemovePod calls the RemovePod interface for the set of configured
	// PreFilter plugins. It returns directly if any of the plugins return any
	// status other than Success.
	RunPreFilterExtensionRemovePod(ctx context.Context, state CycleState, podToSchedule *v1.Pod, podInfoToRemove PodInfo, nodeInfo NodeInfo) *Status
	// RunReservePluginsReserve runs the Reserve method of the set of
	// configured Reserve plugins. If any of these calls returns an error, it
	// does not continue running the remaining ones and returns the error. In
	// such case, pod will not be scheduled.
	RunReservePluginsReserve(ctx context.Context, state CycleState, pod *v1.Pod, nodeName string) *Status
	// RunReservePluginsUnreserve runs the Unreserve method of the set of
	// configured Reserve plugins.
	RunReservePluginsUnreserve(ctx context.Context, state CycleState, pod *v1.Pod, nodeName string)
	// RunNodeLocalProbeFilterPlugins runs the Filter plugins that are statically ScopeNodeLocal
	// (see ScopedPlugin), have no PreFilterExtensions and do not implement ReservePlugin, except
	// the plugins that returned Skip from PreFilter for the pod. It does not add nominated pods,
	// run Reserve plugins or modify state. Because the full pipeline runs the same plugins on the
	// same NodeInfo, a non-success status implies that RunFilterPluginsWithNominatedPods fails too,
	// so callers can use it to reject a node before running PreFilterExtensions or other plugins.
	RunNodeLocalProbeFilterPlugins(ctx context.Context, state CycleState, pod *v1.Pod, nodeInfo NodeInfo) *Status
}
