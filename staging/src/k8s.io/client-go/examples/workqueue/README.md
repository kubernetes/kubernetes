# Workqueue Example

This example demonstrates how to write a controller which follows the states
of watched resources.

It demonstrates how to:
 * combine the workqueue with a cache to a full controller
 * synchronize the controller on startup

The example is based on https://git.k8s.io/community/contributors/devel/sig-api-machinery/controllers.md.

## Running

The controller watches Pods in the `default` namespace. When running outside
the cluster, check access with the same kubeconfig you pass to the controller.

```sh
kubectl --kubeconfig=/my/config auth can-i list pods -n default
kubectl --kubeconfig=/my/config auth can-i watch pods -n default
go run *.go -kubeconfig=/my/config
```


In another terminal, watch the same set of Pods.

```sh
kubectl --kubeconfig=/my/config -n default get pods --watch
```

If the namespace is empty, the controller can be quiet after startup. Look
for `Sync/Add/Update for Pod <name>` when the controller processes an existing
Pod. After a deletion, it can print `Pod default/<name> does not exist anymore`.
The queue stores keys, so several updates to one Pod can result in a single
sync.

Press Ctrl+C in both terminals to stop the controller and the watch.
