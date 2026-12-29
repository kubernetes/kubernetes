# Authenticating outside the cluster

This example shows you how to configure a client with client-go to authenticate
to the Kubernetes API from an application running outside the Kubernetes
cluster.

You can use your kubeconfig file that contains the context information
of your cluster to initialize a client. The kubeconfig file is also used
by the `kubectl` command to authenticate to the clusters.

## Running this example

The example lists Pods across all namespaces and looks up a single Pod in
`default`. Check both permissions using the same kubeconfig as the example.

    kubectl --kubeconfig="$HOME/.kube/config" auth can-i list pods --all-namespaces
    kubectl --kubeconfig="$HOME/.kube/config" auth can-i get pods/example-xxxxx -n default

Run this application with:

    cd out-of-cluster-client-configuration
    go build -o app .
    ./app

Running this application will use the kubeconfig file and then authenticate to the
cluster, and print the number of pods in the cluster every 10 seconds:

    ./app
    There are 3 pods in the cluster
    Pod example-xxxxx in namespace default not found
    ...

The second line is expected if `example-xxxxx` does not exist. The example
handles this lookup failure and continues polling.

Press <kbd>Ctrl</kbd>+<kbd>C</kbd> to quit this application.

> **Note:** You can use the `-kubeconfig` option to use a different config file. By default
this program picks up the default file used by kubectl (when `KUBECONFIG`
environment variable is not set).
