/*
Copyright 2019 The Kubernetes Authors.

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

package workqueue

import (
	"fmt"
	"strings"
	"testing"
	"time"

	clientworkqueue "k8s.io/client-go/util/workqueue"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	testingclock "k8s.io/utils/clock/testing"
)

func TestWorkqueueRetriesMetric(t *testing.T) {
	const queueName = "test-retries"
	queue := clientworkqueue.NewTypedRateLimitingQueueWithConfig(
		clientworkqueue.NewTypedItemExponentialFailureRateLimiter[string](time.Second, time.Minute),
		clientworkqueue.TypedRateLimitingQueueConfig[string]{
			Name:  queueName,
			Clock: testingclock.NewFakeClock(time.Now()),
		},
	)
	t.Cleanup(queue.ShutDown)
	t.Cleanup(func() { retries.Delete(map[string]string{"name": queueName}) })

	checkRetries := func(want int) {
		t.Helper()
		expected := fmt.Sprintf(`
# HELP workqueue_retries_total [BETA] Total number of retries handled by workqueue
# TYPE workqueue_retries_total counter
workqueue_retries_total{name=%q} %d
`, queueName, want)
		if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(expected), "workqueue_retries_total"); err != nil {
			t.Fatal(err)
		}
	}

	checkRetries(0)
	queue.AddRateLimited("item")
	checkRetries(1)
}
