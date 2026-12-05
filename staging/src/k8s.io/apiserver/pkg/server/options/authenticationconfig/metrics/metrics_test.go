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

package metrics

import (
	"fmt"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
)

const (
	testAPIServerID     = "testAPIServerID"
	testAPIServerIDHash = "sha256:14f9d63e669337ac6bfda2e2162915ee6a6067743eddd4e5c374b572f951ff37"
	testConfigData      = `
apiVersion: apiserver.config.k8s.io/v1
kind: AuthenticationConfiguration
jwt:
- issuer:
    url: https://test-issuer
    audiences: [ "aud" ]
  claimMappings:
    username:
      claim: sub
      prefix: ""
`
)

func TestRecordAuthenticationConfigAutomaticReloadFailure(t *testing.T) {
	expectedValue := `
	# HELP apiserver_authentication_config_controller_automatic_reloads_total [BETA] Total number of automatic reloads of authentication configuration split by status and apiserver identity.
    # TYPE apiserver_authentication_config_controller_automatic_reloads_total counter
    apiserver_authentication_config_controller_automatic_reloads_total {apiserver_id_hash="sha256:14f9d63e669337ac6bfda2e2162915ee6a6067743eddd4e5c374b572f951ff37",status="failure"} 1
	`
	metrics := []string{
		namespace + "_" + subsystem + "_automatic_reloads_total",
	}

	authenticationConfigAutomaticReloadsTotal.Reset()
	RegisterMetrics()

	RecordAuthenticationConfigAutomaticReloadFailure(testAPIServerID)
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(expectedValue), metrics...); err != nil {
		t.Fatal(err)
	}
}

func TestRecordAuthenticationConfigAutomaticReloadSuccess(t *testing.T) {
	expectedValue := `
	# HELP apiserver_authentication_config_controller_automatic_reloads_total [BETA] Total number of automatic reloads of authentication configuration split by status and apiserver identity.
    # TYPE apiserver_authentication_config_controller_automatic_reloads_total counter
    apiserver_authentication_config_controller_automatic_reloads_total {apiserver_id_hash="sha256:14f9d63e669337ac6bfda2e2162915ee6a6067743eddd4e5c374b572f951ff37",status="success"} 1
	# HELP apiserver_authentication_config_controller_last_config_info [ALPHA] Information about the last applied authentication configuration with hash as label, split by apiserver identity.
	# TYPE apiserver_authentication_config_controller_last_config_info gauge
	apiserver_authentication_config_controller_last_config_info{apiserver_id_hash="sha256:14f9d63e669337ac6bfda2e2162915ee6a6067743eddd4e5c374b572f951ff37",hash="sha256:ccbcaf98557c273dfc779222d54a5bd3e785ea5330048f3bf4278cf3997b669c"} 1
	`
	metrics := []string{
		namespace + "_" + subsystem + "_automatic_reloads_total",
		namespace + "_" + subsystem + "_last_config_info",
	}

	ResetMetricsForTest()
	RegisterMetrics()

	RecordAuthenticationConfigAutomaticReloadSuccess(testAPIServerID, testConfigData)
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(expectedValue), metrics...); err != nil {
		t.Fatal(err)
	}
}

func TestAuthenticationConfigAutomaticReloadLastTimestampSeconds(t *testing.T) {
	testCases := []struct {
		status      string
		otherStatus string
		record      func(string)
		recordOther func(string)
	}{
		{
			status:      "failure",
			otherStatus: "success",
			record:      RecordAuthenticationConfigAutomaticReloadFailure,
			recordOther: func(id string) { RecordAuthenticationConfigAutomaticReloadSuccess(id, testConfigData) },
		},
		{
			status:      "success",
			otherStatus: "failure",
			record:      func(id string) { RecordAuthenticationConfigAutomaticReloadSuccess(id, testConfigData) },
			recordOther: RecordAuthenticationConfigAutomaticReloadFailure,
		},
	}

	metricName := namespace + "_" + subsystem + "_automatic_reload_last_timestamp_seconds"
	RegisterMetrics()

	for _, tc := range testCases {
		t.Run(tc.status, func(t *testing.T) {
			ResetMetricsForTest()
			t.Cleanup(ResetMetricsForTest)
			synctest.Test(t, func(t *testing.T) {
				const otherAPIServerID = "otherAPIServerID"
				const otherAPIServerIDHash = "sha256:1db76c44fd950e775aef9fe50e3b8b50a8b6a07e8a2d3be2fbd206fa13e0ba32"
				initialTimestamp := float64(time.Now().UnixNano()) / 1e9
				tc.record(otherAPIServerID)
				tc.recordOther(testAPIServerID)

				for range 2 {
					// Time advances inside the synctest bubble without a wall-clock wait.
					time.Sleep(time.Second)
					timestamp := float64(time.Now().UnixNano()) / 1e9
					tc.record(testAPIServerID)
					expectedValue := fmt.Sprintf(`
# HELP apiserver_authentication_config_controller_automatic_reload_last_timestamp_seconds [BETA] Timestamp of the last automatic reload of authentication configuration split by status and apiserver identity.
# TYPE apiserver_authentication_config_controller_automatic_reload_last_timestamp_seconds gauge
apiserver_authentication_config_controller_automatic_reload_last_timestamp_seconds{apiserver_id_hash=%q,status=%q} %g
apiserver_authentication_config_controller_automatic_reload_last_timestamp_seconds{apiserver_id_hash=%q,status=%q} %g
apiserver_authentication_config_controller_automatic_reload_last_timestamp_seconds{apiserver_id_hash=%q,status=%q} %g
`, testAPIServerIDHash, tc.status, timestamp,
						testAPIServerIDHash, tc.otherStatus, initialTimestamp,
						otherAPIServerIDHash, tc.status, initialTimestamp)
					if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(expectedValue), metricName); err != nil {
						t.Fatal(err)
					}
				}
			})
		})
	}
}

func TestRecordAuthenticationConfigAutomaticReloadSuccess_StaleMetricCleanup(t *testing.T) {
	ResetMetricsForTest()
	RegisterMetrics()

	// Record initial success with first config
	firstConfig := "config1"
	RecordAuthenticationConfigAutomaticReloadSuccess(testAPIServerID, firstConfig)

	// Record success with different config - should clean up old metric
	secondConfig := "config2"
	RecordAuthenticationConfigAutomaticReloadSuccess(testAPIServerID, secondConfig)

	// Verify only the latest hash is present
	expectedValue := `
	# HELP apiserver_authentication_config_controller_automatic_reloads_total [BETA] Total number of automatic reloads of authentication configuration split by status and apiserver identity.
    # TYPE apiserver_authentication_config_controller_automatic_reloads_total counter
    apiserver_authentication_config_controller_automatic_reloads_total {apiserver_id_hash="sha256:14f9d63e669337ac6bfda2e2162915ee6a6067743eddd4e5c374b572f951ff37",status="success"} 2
	# HELP apiserver_authentication_config_controller_last_config_info [ALPHA] Information about the last applied authentication configuration with hash as label, split by apiserver identity.
	# TYPE apiserver_authentication_config_controller_last_config_info gauge
	apiserver_authentication_config_controller_last_config_info{apiserver_id_hash="sha256:14f9d63e669337ac6bfda2e2162915ee6a6067743eddd4e5c374b572f951ff37",hash="sha256:f309dd9c31fe24b3e594d2f9420419c48dfe954523245d5f35dc37739970d881"} 1
	`
	metrics := []string{
		namespace + "_" + subsystem + "_automatic_reloads_total",
		namespace + "_" + subsystem + "_last_config_info",
	}

	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(expectedValue), metrics...); err != nil {
		t.Fatal(err)
	}
}
