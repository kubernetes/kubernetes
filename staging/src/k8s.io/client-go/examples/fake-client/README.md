# Fake Client Example

This example demonstrates how to use a fake client with SharedInformerFactory in tests.

It covers:
 * Creating the fake client
 * Setting up real informers
 * Injecting events into those informers

## Running

```
go test -v k8s.io/client-go/examples/fake-client
```

## Why the test waits for the watch

`WaitForCacheSync` tells the test that the informer has processed the initial
list. The watch might still be starting. The fake client does not support
resource versions, so the informer can miss a Pod created between the list
and the start of the watch.

The watch reactor closes `watcherStarted` once the watch is in place. Only
then does the test create `test-ns/my-pod`. The add handler sends the Pod
to a channel, and the test waits for it with a timeout. If the test times
out after a change, check that the watch is established before the create
call. For tests that depend on resource version semantics, use an integration
test with a real API server.
