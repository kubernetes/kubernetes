/*
Copyright 2016 The Kubernetes Authors.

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

package spdy

import (
	"fmt"
	"io"
	"net"
	"net/http"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/moby/spdystream"
	"k8s.io/streaming/pkg/httpstream"
)

func runProxy(t *testing.T, backendUrl string, proxyUrl chan<- string, proxyDone chan<- struct{}, errCh chan<- error) {
	listener, err := net.Listen("tcp4", "localhost:0")
	if err != nil {
		errCh <- err
		return
	}
	defer listener.Close()

	proxyUrl <- listener.Addr().String()

	clientConn, err := listener.Accept()
	if err != nil {
		t.Errorf("proxy: error accepting client connection: %v", err)
		return
	}

	backendConn, err := net.Dial("tcp4", backendUrl)
	if err != nil {
		t.Errorf("proxy: error dialing backend: %v", err)
		return
	}
	defer backendConn.Close()

	var wg sync.WaitGroup
	wg.Add(2)

	go func() {
		defer wg.Done()
		io.Copy(backendConn, clientConn)
	}()

	go func() {
		defer wg.Done()
		io.Copy(clientConn, backendConn)
	}()

	wg.Wait()

	proxyDone <- struct{}{}
}

func runServer(t *testing.T, backendUrl chan<- string, serverDone chan<- struct{}, errCh chan<- error) {
	listener, err := net.Listen("tcp4", "localhost:0")
	if err != nil {
		errCh <- err
		return
	}
	defer listener.Close()

	backendUrl <- listener.Addr().String()

	conn, err := listener.Accept()
	if err != nil {
		t.Errorf("server: error accepting connection: %v", err)
		return
	}

	streamChan := make(chan httpstream.Stream)
	replySentChan := make(chan (<-chan struct{}))
	spdyConn, err := NewServerConnection(conn, func(stream httpstream.Stream, replySent <-chan struct{}) error {
		streamChan <- stream
		replySentChan <- replySent
		return nil
	})
	if err != nil {
		t.Errorf("server: error creating spdy connection: %v", err)
		return
	}

	stream := <-streamChan
	replySent := <-replySentChan
	<-replySent

	buf := make([]byte, 1)
	_, err = stream.Read(buf)
	if err != io.EOF {
		t.Errorf("server: unexpected read error: %v", err)
		return
	}

	<-spdyConn.CloseChan()
	raw := spdyConn.(*connection).conn
	if err := raw.Wait(15 * time.Second); err != nil {
		t.Errorf("server: timed out waiting for connection closure: %v", err)
	}

	serverDone <- struct{}{}
}

func TestConnectionCloseIsImmediateThroughAProxy(t *testing.T) {
	errCh := make(chan error)

	serverDone := make(chan struct{}, 1)
	backendUrlChan := make(chan string)
	go runServer(t, backendUrlChan, serverDone, errCh)

	var backendUrl string
	select {
	case err := <-errCh:
		t.Fatalf("server: error listening: %v", err)
	case backendUrl = <-backendUrlChan:
	}

	proxyDone := make(chan struct{}, 1)
	proxyUrlChan := make(chan string)
	go runProxy(t, backendUrl, proxyUrlChan, proxyDone, errCh)

	var proxyUrl string
	select {
	case err := <-errCh:
		t.Fatalf("error listening: %v", err)
	case proxyUrl = <-proxyUrlChan:
	}

	conn, err := net.Dial("tcp4", proxyUrl)
	if err != nil {
		t.Fatalf("client: error connecting to proxy: %v", err)
	}

	spdyConn, err := NewClientConnection(conn)
	if err != nil {
		t.Fatalf("client: error creating spdy connection: %v", err)
	}

	if _, err := spdyConn.CreateStream(http.Header{}); err != nil {
		t.Fatalf("client: error creating stream: %v", err)
	}

	spdyConn.Close()
	raw := spdyConn.(*connection).conn
	if err := raw.Wait(15 * time.Second); err != nil {
		t.Fatalf("client: timed out waiting for connection closure: %v", err)
	}

	expired := time.NewTimer(15 * time.Second)
	defer expired.Stop()
	i := 0
	for {
		select {
		case <-expired.C:
			t.Fatalf("timed out waiting for proxy and/or server closure")
		case <-serverDone:
			i++
		case <-proxyDone:
			i++
		}
		if i == 2 {
			break
		}
	}
}

func TestConnectionPings(t *testing.T) {
	const pingPeriod = 10 * time.Millisecond
	timeout := time.After(10 * time.Second)

	// Set up server connection.
	listener, err := net.Listen("tcp4", "localhost:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()

	srvErr := make(chan error, 1)
	go func() {
		defer close(srvErr)

		srvConn, err := listener.Accept()
		if err != nil {
			srvErr <- fmt.Errorf("server: error accepting connection: %v", err)
			return
		}
		defer srvConn.Close()

		spdyConn, err := spdystream.NewConnection(srvConn, true)
		if err != nil {
			srvErr <- fmt.Errorf("server: error creating spdy connection: %v", err)
			return
		}

		var pingsSent int64
		srvSPDYConn := newConnection(
			spdyConn,
			func(stream httpstream.Stream, replySent <-chan struct{}) error {
				// Echo all the incoming data.
				go io.Copy(stream, stream)
				return nil
			},
			pingPeriod,
			func() (time.Duration, error) {
				atomic.AddInt64(&pingsSent, 1)
				return 0, nil
			})
		defer srvSPDYConn.Close()

		// Wait for the connection to close, to prevent defers from running
		// early.
		select {
		case <-timeout:
			srvErr <- fmt.Errorf("server: timeout waiting for connection to close")
			return
		case <-srvSPDYConn.CloseChan():
		}

		// Count pings sent by the server.
		gotPings := atomic.LoadInt64(&pingsSent)
		if gotPings < 1 {
			t.Errorf("server: failed to send any pings (check logs)")
		}
	}()

	// Set up client connection.
	clConn, err := net.Dial("tcp4", listener.Addr().String())
	if err != nil {
		t.Fatalf("client: error connecting to proxy: %v", err)
	}
	defer clConn.Close()
	clSPDYConn, err := NewClientConnection(clConn)
	if err != nil {
		t.Fatalf("client: error creating spdy connection: %v", err)
	}
	defer clSPDYConn.Close()
	start := time.Now()
	clSPDYStream, err := clSPDYConn.CreateStream(http.Header{})
	if err != nil {
		t.Fatalf("client: error creating stream: %v", err)
	}
	defer clSPDYStream.Close()

	// Send some data both ways, to make sure pings don't interfere with
	// regular messages.
	in := "foo"
	if _, err := fmt.Fprintln(clSPDYStream, in); err != nil {
		t.Fatalf("client: error writing data to stream: %v", err)
	}
	var out string
	if _, err := fmt.Fscanln(clSPDYStream, &out); err != nil {
		t.Fatalf("client: error reading data from stream: %v", err)
	}
	if in != out {
		t.Errorf("client: received data doesn't match sent data: got %q, want %q", out, in)
	}

	// Wait for at least 2 pings to get sent each way before closing the
	// connection.
	elapsed := time.Since(start)
	if elapsed < 3*pingPeriod {
		time.Sleep(3*pingPeriod - elapsed)
	}
	clSPDYConn.Close()

	select {
	case err, ok := <-srvErr:
		if ok && err != nil {
			t.Error(err)
		}
	case <-timeout:
		t.Errorf("timed out waiting for server to exit")
	}
}

type fakeStream struct{ id uint32 }

func (*fakeStream) Read(p []byte) (int, error)  { return 0, nil }
func (*fakeStream) Write(p []byte) (int, error) { return 0, nil }
func (*fakeStream) Close() error                { return nil }
func (*fakeStream) Reset() error                { return nil }
func (*fakeStream) Headers() http.Header        { return nil }
func (f *fakeStream) Identifier() uint32        { return f.id }

func TestConnectionRemoveStreams(t *testing.T) {
	c := &connection{streams: make(map[uint32]httpstream.Stream)}
	stream0 := &fakeStream{id: 0}
	stream1 := &fakeStream{id: 1}
	stream2 := &fakeStream{id: 2}

	c.registerStream(stream0)
	c.registerStream(stream1)

	if len(c.streams) != 2 {
		t.Fatalf("should have two streams, has %d", len(c.streams))
	}

	// not exists
	c.RemoveStreams(stream2)

	if len(c.streams) != 2 {
		t.Fatalf("should have two streams, has %d", len(c.streams))
	}

	// remove all existing
	c.RemoveStreams(stream0, stream1)

	// remove nil stream should not crash
	c.RemoveStreams(nil)

	if len(c.streams) != 0 {
		t.Fatalf("should not have any streams, has %d", len(c.streams))
	}

}

func TestStreamResetAfterCloseSendsResetToPeer(t *testing.T) {
	timeout := time.After(10 * time.Second)

	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()

	type serverResult struct {
		readData     string
		eofSeen      bool
		writeErr     error
		resetByPeer  bool
		acceptErr    error
		unexpectedOp error
	}
	srvResCh := make(chan serverResult, 1)
	firstWriteDone := make(chan struct{})

	go func() {
		srvConn, err := listener.Accept()
		if err != nil {
			srvResCh <- serverResult{acceptErr: err}
			return
		}
		defer srvConn.Close()

		streamCh := make(chan httpstream.Stream, 1)
		spdyConn, err := NewServerConnection(srvConn, func(stream httpstream.Stream, replySent <-chan struct{}) error {
			streamCh <- stream
			return nil
		})
		if err != nil {
			srvResCh <- serverResult{acceptErr: err}
			return
		}
		defer spdyConn.Close()

		var stream httpstream.Stream
		select {
		case stream = <-streamCh:
		case <-timeout:
			srvResCh <- serverResult{unexpectedOp: fmt.Errorf("timed out waiting for server stream")}
			return
		}

		// Read until half-close EOF from client.
		data, err := io.ReadAll(stream)
		if err != nil {
			srvResCh <- serverResult{unexpectedOp: fmt.Errorf("server ReadAll failed: %v", err)}
			return
		}

		// First write on half-closed stream must succeed.
		if _, err := stream.Write([]byte("first")); err != nil {
			srvResCh <- serverResult{unexpectedOp: fmt.Errorf("server first write failed: %v", err)}
			return
		}
		close(firstWriteDone)

		// Poll Write until the client's RST_STREAM arrives and fails the write.
		var writeErr error
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			_, writeErr = stream.Write([]byte("second"))
			if writeErr != nil {
				break
			}
			time.Sleep(5 * time.Millisecond)
		}

		srvResCh <- serverResult{
			readData:    string(data),
			eofSeen:     true,
			writeErr:    writeErr,
			resetByPeer: stream.(*spdyStream).ResetByPeer(),
		}
	}()

	clConn, err := net.Dial("tcp4", listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer clConn.Close()

	clSPDYConn, err := NewClientConnection(clConn)
	if err != nil {
		t.Fatal(err)
	}
	defer clSPDYConn.Close()

	clStream, err := clSPDYConn.CreateStream(http.Header{})
	if err != nil {
		t.Fatal(err)
	}

	if _, err := clStream.Write([]byte("hello")); err != nil {
		t.Fatalf("client write failed: %v", err)
	}
	// Half-close write side only.
	if err := clStream.Close(); err != nil {
		t.Fatalf("client close failed: %v", err)
	}

	// Wait for first reply chunk and read it.
	select {
	case <-firstWriteDone:
	case <-timeout:
		t.Fatal("timed out waiting for server first write")
	}
	buf := make([]byte, 5)
	if _, err := io.ReadFull(clStream, buf); err != nil {
		t.Fatalf("client read failed: %v", err)
	}
	if string(buf) != "first" {
		t.Fatalf("expected %q, got %q", "first", string(buf))
	}

	// Reset before remote sends FIN: must deliver RST_STREAM to peer.
	if err := clStream.Reset(); err != nil {
		t.Fatalf("client reset failed: %v", err)
	}

	select {
	case res := <-srvResCh:
		if res.acceptErr != nil {
			t.Fatalf("server accept/setup error: %v", res.acceptErr)
		}
		if res.unexpectedOp != nil {
			t.Fatal(res.unexpectedOp)
		}
		if res.readData != "hello" || !res.eofSeen {
			t.Fatalf("expected server to read %q with EOF, got %q (eof=%v)", "hello", res.readData, res.eofSeen)
		}
		if res.writeErr == nil {
			t.Fatal("expected server write after client Reset to fail, got nil")
		}
		if !res.resetByPeer {
			t.Fatal("expected server stream ResetByPeer() to be true")
		}
	case <-timeout:
		t.Fatal("timed out waiting for server result")
	}
}
