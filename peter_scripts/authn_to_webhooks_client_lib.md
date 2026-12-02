- [ ] 
  - dummy webhook: can just make dumb http server that dumps http request to stdout and returns 500
  - agnhost is a dummy webhook:
    - image: registry.k8s.io/e2e-test-images/agnhost:2.56
    - https://github.com/kubernetes/kubernetes/blob/5f6a3de825c51c2b453aa46bca0919c61a1fe0c1/test/images/agnhost/agnhost.go
  - sample webhook: https://github.com/kubernetes/kubernetes/tree/5f6a3de825c51c2b453aa46bca0919c61a1fe0c1/test/images/agnhost#webhook-kubernetes-external-admission-webhook
- use kube-system namespace for webhook acquisition service account
  - this is where the rbac rules are bootstrapped, so serviceaccount bootstrap
    is likely nearby:
    - https://github.com/kubernetes/kubernetes/blob/5f6a3de825c51c2b453aa46bca0919c61a1fe0c1/plugin/pkg/auth/authorizer/rbac/bootstrappolicy/controller_policy.go
- kind build node-image $(realpath .) # in k/k directory, custom kube-apiserver in kind node
- kind create cluster --image=kindest/node:latest --config ~/kind-configs/trustbundles.yaml # run the custom node
- sample kind config:
    ```yaml
    kind: Cluster
    apiVersion: kind.x-k8s.io/v1alpha4
    nodes:
    - role: control-plane
      kubeadmConfigPatches:
      - |
        kind: ClusterConfiguration
        apiServer:
            extraArgs:
              feature-gates: "KubeAPIServerWorkloadsTrust=true"
        controllerManager:
          extraArgs:
            v: "2"
      - |
        apiVersion: kubelet.config.k8s.io/v1beta1
        kind: KubeletConfiguration
        featureGates:
          ClusterTrustBundleProjection: true
          ClusterTrustBundle: true
          PodCertificateRequest: true
    ```
- start with just client, no caching
- client for serviceaccount tokens
  - https://github.com/kubernetes/kubernetes/blob/5f6a3de825c51c2b453aa46bca0919c61a1fe0c1/staging/src/k8s.io/kubectl/pkg/cmd/create/create_token.go#L255
- cache solution: staging/src/k8s.io/apimachinery/pkg/util/cache/lruexpirecache.go
