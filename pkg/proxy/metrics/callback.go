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

package metrics

import (
	"k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/klog/v2"
)

// MetricCollector is implemented by proxy backends that register custom metrics
type MetricCollector interface {
	CollectMetric(name string, desc *metrics.Desc, ch chan<- metrics.Metric) error
}

// RegisterCallbackMetric registers a metric that requires a callback
func RegisterCallbackMetric(metric *CallbackMetric, collector MetricCollector) {
	metric.collector = collector
	legacyregistry.CustomMustRegister(metric)
}

type CallbackMetric struct {
	metrics.BaseStableCollector
	Name        string
	description *metrics.Desc
	collector   MetricCollector
}

var _ metrics.StableCollector = &CallbackMetric{}

func newCallbackMetric(name string, desc *metrics.Desc) *CallbackMetric {
	return &CallbackMetric{
		Name:        name,
		description: desc,
	}
}

// DescribeWithStability is part of the metrics.StableCollector interface.
func (n *CallbackMetric) DescribeWithStability(ch chan<- *metrics.Desc) {
	ch <- n.description
}

// CollectWithStability is part of the metrics.StableCollector interface.
func (n *CallbackMetric) CollectWithStability(ch chan<- metrics.Metric) {
	err := n.collector.CollectMetric(n.Name, n.description, ch)
	if err != nil {
		klog.ErrorS(err, "failed to collect backend metrics")
	}
}
