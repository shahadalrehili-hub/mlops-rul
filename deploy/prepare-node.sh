#!/usr/bin/env bash
# One-time setup of a node through a short-lived privileged pod (no SSH needed),
# then a pull test of the edge image from the Mac registry.
# Usage: deploy/prepare-node.sh <node> [new edgeadmin password]
set -euo pipefail
NODE="$1"
NEW_PASSWORD="${2:-}"
IMAGE="192.168.64.1:5002/rul-edge:v1"
HERE="$(cd "$(dirname "$0")" && pwd)"

wait_for() {  # wait until a pod has finished; prints its phase
  local pod="$1" phase=""
  for _ in $(seq 1 60); do
    phase=$(kubectl get pod "$pod" -o jsonpath='{.status.phase}' 2>/dev/null || true)
    if [ "$phase" = "Succeeded" ] || [ "$phase" = "Failed" ]; then break; fi
    sleep 5
  done
  echo "${phase:-Unknown}"
}

kubectl create configmap node-setup --from-file=node-setup.sh="$HERE/node-setup.sh" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

# 1. Setup
kubectl delete pod "node-setup-$NODE" --ignore-not-found >/dev/null
kubectl apply -f - >/dev/null <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: node-setup-$NODE
spec:
  nodeSelector:
    kubernetes.io/hostname: $NODE
  tolerations:
    - operator: Exists
  hostPID: true
  restartPolicy: Never
  containers:
    - name: setup
      image: debian:bookworm-slim
      command: ["sh", "-c", "cp /setup/node-setup.sh /host/tmp/node-setup.sh && nsenter -t 1 -m -u -i -n -p -- sh /tmp/node-setup.sh"]
      env:
        - name: NEW_PASSWORD
          value: "$NEW_PASSWORD"
      securityContext:
        privileged: true
      volumeMounts:
        - { name: host, mountPath: /host }
        - { name: setup, mountPath: /setup }
  volumes:
    - name: host
      hostPath: { path: / }
    - name: setup
      configMap: { name: node-setup }
EOF
SETUP=$(wait_for "node-setup-$NODE")
kubectl delete pod "node-setup-$NODE" --ignore-not-found >/dev/null
echo "$NODE setup: $SETUP"
[ "$SETUP" = "Succeeded" ] || exit 1

# 2. Pull test, after containerd has restarted
sleep 15
kubectl delete pod "pull-test-$NODE" --ignore-not-found >/dev/null
kubectl apply -f - >/dev/null <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: pull-test-$NODE
spec:
  nodeSelector:
    kubernetes.io/hostname: $NODE
  restartPolicy: Never
  containers:
    - name: test
      image: $IMAGE
      command: ["true"]
EOF
PULL=$(wait_for "pull-test-$NODE")
kubectl delete pod "pull-test-$NODE" --ignore-not-found >/dev/null
echo "$NODE pull test: $PULL"
[ "$PULL" = "Succeeded" ]
