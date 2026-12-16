#!/usr/bin/env bash

# Copyright 2022 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -o errexit
set -o nounset
set -o pipefail

# Runs tests for kubectl diff
run_kubectl_events_tests() {
    set -o nounset
    set -o errexit

    create_and_use_new_namespace
    kube::log::status "Testing kubectl events"

    ### Create a new namespace
    # Pre-condition: the test-events namespace does not exist
    kube::test::get_object_assert 'namespaces' "{{range.items}}{{ if eq ${id_field:?} \"test-events\" }}found{{end}}{{end}}:" ':'
    # Command
    kubectl create namespace test-events
    # Post-condition: namespace 'test-events' is created.
    kube::test::get_object_assert 'namespaces/test-events' "{{$id_field}}" 'test-events'

    # Pre-condition: event does not exist for CronJob/pi in any namespace
    output_message=$(kubectl events -A "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_not_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_not_string "${output_message}" "CronJob/pi"

    # Pre-condition: cronjob does not exist in test-events namespace
    kube::test::get_object_assert 'cronjob --namespace=test-events' "{{range.items}}{{ if eq $id_field \"pi\" }}found{{end}}{{end}}:" ':'
    ### Create a cronjob in a specific namespace
    kubectl create cronjob pi --schedule="59 23 31 2 *" --namespace=test-events "--image=$IMAGE_PERL" -- perl -Mbignum=bpi -wle 'print bpi(20)' "${kube_flags[@]:?}"
    ### Create a crd
    kubectl create -f - << __EOF__
{
  "kind": "CustomResourceDefinition",
  "apiVersion": "apiextensions.k8s.io/v1",
  "metadata": {
    "name": "cronjobs.example.com"
  },
  "spec": {
    "group": "example.com",
    "scope": "Namespaced",
    "names": {
      "plural": "cronjobs",
      "singular": "cronjob",
      "kind": "Cronjob"
    },
    "versions": [
      {
        "name": "v1",
        "served": true,
        "storage": true,
        "schema": {
          "openAPIV3Schema": {
            "type": "object",
            "properties": {
              "spec": {
                "type": "object",
                "properties": {
                  "image": {"type": "string"}
                }
              }
            }
          }
        }
      }
    ]
  }
}
__EOF__

    kubectl wait --timeout=2s --for=condition=Established=true crd/cronjobs.example.com
    ### Create a example.com/v1 Cronjob in a specific namespace
    kubectl create -f - << __EOF__
{
  "kind": "Cronjob",
  "apiVersion": "example.com/v1",
  "metadata": {
    "name": "pi",
    "namespace": "test-events"
  },
  "spec": {
    "image": "test"
  }
}
__EOF__

    # Post-Condition: assertion object exists
    kube::test::get_object_assert 'cronjob/pi --namespace=test-events' "{{$id_field}}" 'pi'

    # Post-Condition: events --all-namespaces returns event for CronJob/pi
    output_message=$(kubectl events -A "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"

    # Post-Condition: events for test-events namespace returns event for CronJob/pi
    output_message=$(kubectl events -n test-events "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"

    # Post-Condition: events returns event for CronJob/pi when --for flag is used
    output_message=$(kubectl events -n test-events --for=CronJob/pi "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"

    # Post-Condition: events returns event for fully qualified CronJob.v1.batch/pi when --for flag is used
    output_message=$(kubectl events -n test-events --for Cronjob.v1.batch/pi "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"

    # Post-Condition: events not returns event for fully qualified Cronjob.v1.example.com/pi when --for flag is used
    output_message=$(kubectl events -n test-events --for Cronjob.v1.example.com/pi "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_not_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_not_string "${output_message}" "CronJob/pi"

    # Post-Condition: events returns event for fully qualified without version CronJob.batch/pi when --for flag is used
    output_message=$(kubectl events -n test-events --for=CronJob.batch/pi "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"

    # Post-Condition: events returns event for CronJob/pi when watch is enabled
    output_message=$(kubectl events -n test-events --for=CronJob/pi --watch --request-timeout=1 "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"

    # Post-Condition: events returns event for CronJob/pi when filtered by Warning
    output_message=$(kubectl events -n test-events --for=CronJob/pi --types=Warning "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"

    # Post-Condition: events not returns event for CronJob/pi when filtered only by Normal
    output_message=$(kubectl events -n test-events --for=CronJob/pi --types=Normal "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_not_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_not_string "${output_message}" "CronJob/pi"

    # Post-Condition: events returns event for CronJob/pi without headers
    output_message=$(kubectl events -n test-events --for=CronJob/pi --no-headers "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_not_string "${output_message}" "LAST SEEN"
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"

    # Post-Condition: events returns event for CronJob/pi in json format
    output_message=$(kubectl events -n test-events --for=CronJob/pi --output=json "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" '"reason": "InvalidSchedule"'
    kube::test::if_has_string "${output_message}" '"kind": "CronJob"'
    kube::test::if_has_string "${output_message}" '"name": "pi"'

    # Post-Condition: events returns event for CronJob/pi in yaml format
    output_message=$(kubectl events -n test-events --for=CronJob/pi --output=yaml "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "reason: InvalidSchedule"
    kube::test::if_has_string "${output_message}" "kind: CronJob"
    kube::test::if_has_string "${output_message}" "name: pi"

    # Post-Condition: an event whose message spans several lines is cut at the
    # first line break, so that the remaining lines cannot be emitted as extra
    # rows and break the table. This is what the table printer behind
    # "kubectl get events" already does.
    kubectl create -f - << __EOF__
{
  "kind": "Event",
  "apiVersion": "v1",
  "metadata": {
    "name": "multiline.test",
    "namespace": "test-events"
  },
  "involvedObject": {
    "kind": "Pod",
    "apiVersion": "v1",
    "name": "multiline",
    "namespace": "test-events"
  },
  "type": "Warning",
  "reason": "Unhealthy",
  "message": "Readiness probe failed: first line\nsecond line",
  "firstTimestamp": "2022-01-01T00:00:00Z",
  "lastTimestamp": "2022-01-01T00:00:00Z",
  "count": 1
}
__EOF__

    output_message=$(kubectl events -n test-events --for=Pod/multiline "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" "Readiness probe failed: first line..."
    kube::test::if_has_not_string "${output_message}" "second line"

    # Post-Condition: events returns events when --chunk-size is set and sends the expected limit
    output_message=$(kubectl --v=6 events -n test-events --chunk-size=1 "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" '"Response" verb="GET" url=".*/api/v1/namespaces/test-events/events?limit=1" status="200 OK"'
    kube::test::if_has_string "${output_message}" '"Response" verb="GET" url=".*/api/v1/namespaces/test-events/events?continue=.*&limit=1" status="200 OK"'
    kube::test::if_has_string "${output_message}" "InvalidSchedule"
    kube::test::if_has_string "${output_message}" "CronJob/pi"
    kube::test::if_has_string "${output_message}" "Readiness probe failed: first line..."

    # Post-Condition: events defaults to chunk-size=500
    output_message=$(kubectl --v=6 events -n test-events "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" '"Response" verb="GET" url=".*/api/v1/namespaces/test-events/events?limit=500" status="200 OK"'

    # Post-Condition: events disables chunking when --chunk-size=0
    output_message=$(kubectl --v=6 events -n test-events --chunk-size=0 "${kube_flags[@]:?}" 2>&1)
    kube::test::if_has_string "${output_message}" '"Response" verb="GET" url=".*/api/v1/namespaces/test-events/events" status="200 OK"'

    #Clean up
    kubectl delete event multiline.test --namespace=test-events
    kubectl delete cronjob pi --namespace=test-events
    kubectl delete cronjobs.v1.example.com pi --namespace=test-events
    kubectl delete crd cronjobs.example.com
    kubectl delete namespace test-events

    set +o nounset
    set +o errexit
}
