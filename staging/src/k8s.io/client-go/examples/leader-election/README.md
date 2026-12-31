# Leader Election Example

This example demonstrates how to use the leader election package.

## Running

Run the following three commands in separate terminals. Each terminal needs a unique `id`.

```bash
# first terminal
go run main.go -kubeconfig=/path/to/kubeconfig -logtostderr=true -lease-lock-name=example -lease-lock-namespace=default -id=1

# second terminal
go run main.go -kubeconfig=/path/to/kubeconfig -logtostderr=true -lease-lock-name=example -lease-lock-namespace=default -id=2

# third terminal
go run main.go -kubeconfig=/path/to/kubeconfig -logtostderr=true -lease-lock-name=example -lease-lock-namespace=default -id=3
```

> You can ignore the `-kubeconfig` flag if you are running these commands in the Kubernetes cluster.

## Observe a leadership change

In a fourth terminal, watch the Lease shared by all three processes. The
holder identity matches the `-id` of the current leader.

```sh
kubectl --kubeconfig=/path/to/kubeconfig -n default get lease example --watch \
  -o custom-columns='HOLDER:.spec.holderIdentity,TRANSITIONS:.spec.leaseTransitions'
```

Stop the process whose ID matches the holder. Watch for a different ID and
an increase in the transition count. If the leader exits without releasing
the Lease, the other candidates must wait for it to expire.

Stop the remaining processes and the watch. If you created the Lease for
this example, delete it after all candidates have stopped.

```sh
kubectl --kubeconfig=/path/to/kubeconfig -n default delete lease example
```
