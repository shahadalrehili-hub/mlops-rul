"""Staged rollout of a release to the edges: edge3 -> edge2 -> edge1.

    python -m mlops.rollout --version 2
    python -m mlops.rollout --version 2 --drill edge2     # acceptance test: break edge2, prove the rollback

Before touching anything, every edge must be healthy and receiving traffic on its current release;
otherwise the rollout is aborted and the release keeps its status (a broken fleet is not the release's fault).

The release (status 'ready') becomes 'canary', then each edge in turn gets the new image and must pass:
  1. ready      the new pod is up (kubectl rollout status)
  2. version    the edge reports the intended release on its board
  3. MQTT       the edge is connected to the broker
  4. activity   fresh readings arrive and produce predictions, with no new errors
                (a prediction is only counted when it is a finite number)
While the canary runs, the fleet monitor on the Mac runs the release's monitor in shadow.
After the last edge, one more check before production:
  5. monitor    the release's monitor is loaded by the fleet monitor and keeps deciding on fresh data
If any check fails, every edge updated so far gets its previous image back and the release becomes
'failed' (tags failed_reason, failed_edge). If all edges pass, the release becomes 'production'
and the old production release becomes 'previous'. During the rollout, production does not change.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

from mlops import lifecycle as L

ORDER = ["edge3", "edge2", "edge1"]
REGISTRY = "192.168.64.1:5002"   # the image registry as seen from the edges
REGISTRY_API = os.environ.get("REGISTRY_API", "http://localhost:5002")  # the same registry, from this Mac
MANIFEST_TYPES = ", ".join(["application/vnd.oci.image.index.v1+json",
                            "application/vnd.docker.distribution.manifest.list.v2+json",
                            "application/vnd.docker.distribution.manifest.v2+json"])
BROKER = "192.168.64.1"
DRILL_BROKER = "192.0.2.1"       # TEST-NET address, never reachable: the drill's injected fault
CONTAINER = "rul-edge"
MONITOR_BOARD = os.environ.get("FLEET_MONITOR_BOARD", "http://localhost:8010/metrics")


class RolloutAborted(Exception):
    pass


def image_for(version, digest=None):
    """Edge image of a release. With its digest, an edge can never run a stale image cached under the same tag."""
    return f"{REGISTRY}/rul-edge:v{version}" + (f"@{digest}" if digest else "")


def version_of(image):
    m = re.search(r":v(\d+)(?:@sha256:[0-9a-f]+)?$", image or "")
    return int(m.group(1)) if m else None


def registry_digest(version):
    """Digest of rul-edge:v<version> in the registry (the image Jenkins has just pushed)."""
    req = urllib.request.Request(f"{REGISTRY_API}/v2/rul-edge/manifests/v{version}", method="HEAD",
                                 headers={"Accept": MANIFEST_TYPES})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.headers["Docker-Content-Digest"]


def parse_board(text):
    """Prometheus text -> {'name': value, 'name{labels}': value}."""
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.rpartition(" ")
            try:
                out[key] = float(value)
            except ValueError:
                pass
    return out


def release_on_board(board):
    """Release version an edge reports, from edge_release_info{version=...}."""
    for key in board:
        m = re.match(r'edge_release_info\{.*version="(\d+)"', key)
        if m:
            return int(m.group(1))
    v = board.get("edge_model_version")
    return int(v) if v is not None else None


class Cluster:
    """The edge Deployments, through kubectl (KUBECONFIG from the environment)."""

    def _kubectl(self, *args, check=True):
        return subprocess.run(["kubectl", *args], capture_output=True, text=True, check=check)

    def digest(self, version):
        return registry_digest(version)

    def image(self, edge):
        return self._kubectl("get", "deployment", f"rul-{edge}", "-o",
                             "jsonpath={.spec.template.spec.containers[0].image}").stdout.strip()

    def deploy(self, edge, image, broker=BROKER):
        """Image and broker changed together, so the edge restarts once."""
        patch = {"spec": {"template": {"spec": {"containers": [
            {"name": CONTAINER, "image": image, "env": [{"name": "MQTT_BROKER", "value": broker}]}]}}}}
        self._kubectl("patch", "deployment", f"rul-{edge}", "-p", json.dumps(patch))

    def wait_ready(self, edge, timeout=180):
        r = self._kubectl("rollout", "status", f"deployment/rul-{edge}", f"--timeout={timeout}s", check=False)
        return r.returncode == 0

    def board_url(self, edge):
        ip = self._kubectl("get", "node", edge, "-o",
                           'jsonpath={.status.addresses[?(@.type=="InternalIP")].address}').stdout.strip()
        return f"http://{ip}:8000/metrics"


def read_board(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return parse_board(r.read().decode())


def check_edge(read, version, min_predictions=10, window=120, poll=5, sleep=time.sleep, clock=time.monotonic):
    """Checks 2-4 on one edge's board. Returns (True, summary) or (False, reason)."""
    deadline, start, reason = clock() + window, None, "board unreachable"
    while True:
        try:
            board = read()
        except Exception:
            board = None
        if board is not None:
            served = release_on_board(board)
            done, errors = board.get("edge_predictions_total", 0.0), board.get("edge_errors_total", 0.0)
            if start is None:
                start = (done, errors)
            if served != version:
                reason = f"serves v{served} instead of v{version}"
            elif board.get("edge_mqtt_connected") != 1.0:
                reason = "not connected to MQTT"
            elif errors > start[1]:
                return False, f"{int(errors - start[1])} readings failed to produce a prediction"
            elif done - start[0] >= min_predictions:
                return True, f"v{version}, MQTT connected, {int(done - start[0])} fresh predictions, no errors"
            else:
                reason = f"only {int(done - start[0])} fresh predictions in {window}s"
        if clock() >= deadline:
            return False, reason
        sleep(poll)


def check_monitor(read, role, version, min_steps=3, window=120, poll=5, sleep=time.sleep, clock=time.monotonic):
    """Check 5 on the fleet monitor's board: the release's monitor runs in this role and keeps deciding."""
    deadline, start, reason = clock() + window, None, "fleet monitor board unreachable"
    while True:
        try:
            board = read()
        except Exception:
            board = None
        if board is not None:
            loaded = any(re.match(rf'fleet_monitor_release_info\{{role="{role}",.*version="{version}"\}}', k)
                         for k in board)
            step = board.get(f'fleet_monitor_decided_step{{role="{role}"}}')
            if not loaded:
                reason = f"no {role} monitor of v{version} loaded"
            elif step is None:
                reason = f"the {role} monitor has not decided yet"
            else:
                start = step if start is None else start
                if step - start >= min_steps:
                    return True, f"{role} monitor v{version} deciding (fleet step {int(step)})"
                reason = f"the {role} monitor decided only {int(step - start)} new time steps in {window}s"
        if clock() >= deadline:
            return False, reason
        sleep(poll)


def fleet_monitor_check(role, version):
    """Check 5 on the real fleet monitor (on this Mac)."""
    return check_monitor(lambda: read_board(MONITOR_BOARD), role, version)


def edge_check(cluster, edge, version):
    """Checks 2-4 on a real edge, read from its metrics board."""
    url = cluster.board_url(edge)
    return check_edge(lambda: read_board(url), version)


def rollout(client, cluster, version, order=ORDER, drill=None, check=edge_check, monitor_check=fleet_monitor_check,
            log=print):
    """Roll one ready release out edge by edge. Returns True on production, False after a rollback."""
    status = L.status(client, version)
    if status != "ready":
        raise RolloutAborted(f"v{version} is '{status}'; only a 'ready' release can be rolled out")

    previous = {edge: cluster.image(edge) for edge in order}
    for edge in order:  # pre-flight: the fleet must be healthy before the release is judged
        ok, msg = check(cluster, edge, version_of(previous[edge]))
        if not ok:
            raise RolloutAborted(f"{edge} is not healthy before the rollout: {msg}")
        log(f"pre-flight {edge}: {msg}")
    production = L.alias(client, "production")
    if production is not None:
        ok, msg = monitor_check("active", production)
        if not ok:
            raise RolloutAborted(f"the fleet monitor is not healthy before the rollout: {msg}")
        log(f"pre-flight fleet monitor: {msg}")

    image = image_for(version, cluster.digest(version))
    L.set_status(client, version, "canary", reason=f"rollout {' -> '.join(order)}")
    log(f"image {image}")
    updated = []
    for edge in order:
        log(f"{edge}: deploying v{version}" + (" (drill: broken MQTT broker)" if drill == edge else ""))
        updated.append(edge)
        cluster.deploy(edge, image, DRILL_BROKER if drill == edge else BROKER)
        if cluster.wait_ready(edge):
            ok, msg = check(cluster, edge, version)
        else:
            ok, msg = False, "the new pod did not become ready"
        log(f"{edge}: {'passed' if ok else 'FAILED'}: {msg}")
        if not ok:
            restore(client, cluster, updated, previous, log)
            L.set_status(client, version, "failed", reason=f"{edge}: {msg}", edge=edge)
            log(f"v{version} failed on {edge}; production unchanged")
            return False
        L.set_edge_version(client, edge, version)

    ok, msg = monitor_check("shadow", version)
    log(f"fleet monitor: {'passed' if ok else 'FAILED'}: {msg}")
    if not ok:
        restore(client, cluster, updated, previous, log)
        L.set_status(client, version, "failed", reason=f"fleet monitor: {msg}")
        log(f"v{version} failed: its monitor is not running; production unchanged")
        return False

    L.promote(client, version)
    log(f"v{version} is production on {', '.join(order)}")
    return True


def restore(client, cluster, edges, previous, log=print):
    """Rollback: every updated edge gets its previous image and the normal broker back."""
    for edge in reversed(edges):
        cluster.deploy(edge, previous[edge], BROKER)
        ready = cluster.wait_ready(edge)
        L.set_edge_version(client, edge, version_of(previous[edge]))
        log(f"{edge}: rolled back to v{version_of(previous[edge])}" + ("" if ready else " (pod not ready yet)"))


def main():
    import mlflow
    from mlflow import MlflowClient

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--drill", choices=["none"] + ORDER, default="none",
                    help="acceptance test: deploy this edge with an unreachable broker so its checks fail")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    try:
        ok = rollout(client, Cluster(), a.version, drill=None if a.drill == "none" else a.drill)
    except RolloutAborted as e:
        print(f"rollout aborted: {e}")
        sys.exit(2)
    finally:
        L.print_status(client)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
