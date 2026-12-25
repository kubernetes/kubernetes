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

package pod

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/go-logr/logr"
	"github.com/gorilla/websocket"

	"k8s.io/apimachinery/pkg/util/remotecommand"
	"k8s.io/client-go/ktesting"
	"k8s.io/client-go/rest"
)

// TestExecCanceled needs the race detector to notice unsafe access to the output.
func TestExecCanceled(t *testing.T) {
	streaming := make(chan struct{})
	upgrader := websocket.Upgrader{Subprotocols: []string{remotecommand.StreamProtocolV5Name}}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		// Writing fails once the client closes the connection.
		for i := 0; err == nil; i++ {
			// Cancel only after some output, so that the client is still copying it.
			if i == 1000 {
				close(streaming)
			}
			err = conn.WriteMessage(websocket.BinaryMessage, []byte{remotecommand.StreamStdOut, 'x'})
		}
	}))
	defer server.Close()

	// The client still logs after the test, which would change the output that TestFailureOutput checks.
	tCtx := ktesting.Init(t).WithRESTConfig(&rest.Config{Host: server.URL}).WithLogger(logr.Discard()).WithCancel()
	go func() {
		<-streaming
		tCtx.Cancel("test cancels exec")
	}()

	_, _, err := Exec(tCtx, ExecOptions{Command: []string{"yes"}, Namespace: "ns", PodName: "pod", CaptureStdout: true})
	if !errors.Is(err, context.Canceled) {
		t.Errorf("expected context.Canceled, got: %v", err)
	}
}
