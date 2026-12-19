import argparse
import json
import os
import shutil
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt
from prometheus_client import Counter, Gauge, start_http_server

from fleet.monitor import FleetHistory, FleetMonitor
from p7 import monitor_store as MS

MODEL_NAME = "rul-release"

TELEMETRY = Counter("fleet_telemetry", "Telemetry messages received", ["edge"])
LABELS = Counter("fleet_labels", "Engine end-of-life labels received")
LAST_TELEMETRY = Gauge("fleet_last_telemetry_timestamp_seconds", "Arrival time of the latest telemetry")
MQTT_UP = Gauge("fleet_mqtt_connected", "1 when connected to the MQTT broker")
RELEASE = Gauge("fleet_monitor_release_info", "Release whose monitor runs in each role", ["role", "version", "semver"])
DECIDED = Gauge("fleet_monitor_decided_step", "Latest fleet time step each monitor has decided on", ["role"])
DECIDE_SECONDS = Gauge("fleet_monitor_decide_seconds", "Duration of the latest decision run", ["role"])
DECISIONS = Counter("fleet_decisions", "Monitor decisions", ["action", "role"])
ROWS = Gauge("fleet_history_rows", "Readings kept in the fleet history")
EVENT_LABELS = ["role", "action", "outcome", "release", "semver", "engine", "edge", "step", "sensors", "reason"]
EVENTS = Gauge("fleet_event_info", "Recent decisions and RETRAIN requests from the event log (value: time in ms)",
               EVENT_LABELS)
RELEASES = Gauge("fleet_release_status_info", "Lifecycle state of every release in MLflow", ["version", "semver", "status"])


def event_labels(e):
    def text(v):
        return "-" if v is None or v == "" or v == [] else (", ".join(v) if isinstance(v, list) else str(v))
    return dict(role=text(e.get("role")), action=text(e.get("action")), outcome=text(e.get("outcome")),
                release=text(e.get("release_version")), semver=text(e.get("semver")), engine=text(e.get("engine")),
                edge=text(e.get("edge")), step=text(e.get("step")), sensors=text(e.get("sensors")),
                reason=text(e.get("reason")))


def show_recent_events(path, keep=200):
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()[-keep:] if path.exists() else []
    EVENTS.clear()
    for line in lines:
        try:
            e = json.loads(line)
            EVENTS.labels(**event_labels(e)).set(round(float(e["ts"]) * 1000))
        except (ValueError, KeyError):
            pass


def release_monitor(client, version, cache):
    import mlflow
    folder = Path(cache) / f"v{version}"
    if not folder.exists():
        tmp = Path(cache) / f"v{version}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}/{version}", dst_path=str(tmp))
        tmp.rename(folder)
    found = sorted(folder.glob("artifacts/*/monitor_v*.joblib"))
    if not found:
        raise FileNotFoundError(f"release v{version} has no monitor")
    return MS.load(found[-1].with_suffix(""))


def lifecycle(client):
    prod = client.get_registered_model(MODEL_NAME).aliases.get("production")
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    rows = {(v.version, v.tags.get("semver", "-"), v.tags.get("status", "-")) for v in versions}
    if rows != getattr(lifecycle, "shown", None):
        RELEASES.clear()
        lifecycle.shown = rows
    for v in versions:
        RELEASES.labels(v.version, v.tags.get("semver", "-"), v.tags.get("status", "-")).set(int(v.version))
    canary = [v.version for v in versions if v.tags.get("status") == "canary"]
    return (int(prod) if prod else None), (int(max(canary, key=int)) if canary else None)


class Service:
    def __init__(self, client, cache, events_file):
        self.client, self.cache, self.events_file = client, cache, Path(events_file)
        self.history, self.lock = FleetHistory(), threading.Lock()
        self.monitors = {}
        self.run = None

    def monitor_for(self, version, role):
        semver = self.client.get_model_version(MODEL_NAME, str(version)).tags.get("semver", "unknown")
        m = FleetMonitor(self.history, release_monitor(self.client, version, self.cache), version, semver, role)
        with self.lock:
            m.new_events(publish=False)
        return m

    def follow_lifecycle(self):
        prod, canary = lifecycle(self.client)
        active, shadow = self.monitors.get("active"), self.monitors.get("shadow")
        if prod is not None and (active is None or active.version != prod):
            if shadow is not None and shadow.version == prod:
                shadow.role, self.monitors["active"] = "active", shadow
                self.monitors.pop("shadow")
            else:
                self.monitors["active"] = self.monitor_for(prod, "active")
            print(f"active monitor: release v{prod}", flush=True)
        shadow = self.monitors.get("shadow")
        if canary is None and shadow is not None:
            self.monitors.pop("shadow")
            print(f"shadow monitor v{shadow.version} stopped (canary ended)", flush=True)
        elif canary is not None and (shadow is None or shadow.version != canary):
            self.monitors["shadow"] = self.monitor_for(canary, "shadow")
            print(f"shadow monitor: release v{canary} (canary)", flush=True)
        running = {(role, m.version) for role, m in self.monitors.items()}
        if running != getattr(self, "shown", None):
            for gauge in (RELEASE, DECIDED, DECIDE_SECONDS):
                gauge.clear()
            self.shown = running
        for role, m in self.monitors.items():
            RELEASE.labels(role, str(m.version), m.semver).set(1)

    def decide(self, mqtt_client):
        for role, m in list(self.monitors.items()):
            start = time.perf_counter()
            with self.lock:
                events = m.new_events()
                ROWS.set(len(self.history.rows))
            DECIDE_SECONDS.labels(role).set(round(time.perf_counter() - start, 3))
            DECIDED.labels(role).set(m.decided_step)
            for e in events:
                self.record(e, mqtt_client)
        show_recent_events(self.events_file)

    def record(self, event, mqtt_client):
        DECISIONS.labels(event["action"], event["role"]).inc()
        line = json.dumps(event)
        with open(self.events_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        mqtt_client.publish(f"fleet/events/{event['role']}", line, qos=1)
        where = f" engine {event['engine']} ({event['edge']})" if event["engine"] is not None else ""
        print(f"[{event['role']} v{event['release_version']}] step {event['step']}: {event['action']}{where} "
              f"- {event['reason']}", flush=True)


def main():
    import mlflow
    from mlflow import MlflowClient

    ap = argparse.ArgumentParser()
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=8010, help="metrics board")
    ap.add_argument("--every", type=float, default=10.0, help="seconds between decision runs")
    ap.add_argument("--cache", default="build/fleet-releases", help="releases downloaded from MLflow")
    ap.add_argument("--events", default=os.path.expanduser("~/mlops-data/fleet_events.jsonl"))
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    Path(a.events).parent.mkdir(parents=True, exist_ok=True)
    svc = Service(MlflowClient(), a.cache, a.events)
    start_http_server(a.port)

    def on_connect(client, userdata, flags, reason_code, properties):
        MQTT_UP.set(1)
        client.subscribe([("telemetry/#", 1), ("labels/#", 1), ("fleet/run", 1)])
        print(f"Connected to the broker at {a.broker}; listening on telemetry/# and labels/#", flush=True)

    def on_disconnect(client, userdata, flags, reason_code, properties):
        MQTT_UP.set(0)

    def on_message(client, userdata, msg):
        try:
            m = json.loads(msg.payload)
            with svc.lock:
                if msg.topic == "fleet/run":
                    if svc.run is not None and m["run"] != svc.run:
                        svc.history.reset()
                        print(f"new fleet run {m['run']} ({m['scenario']}): fleet history cleared", flush=True)
                    svc.run = m["run"]
                elif msg.topic.startswith("labels/"):
                    svc.history.add_label(m["engine_id"], m["failed_after_flight"], m["time_step"])
                    LABELS.inc()
                else:
                    svc.history.add(m)
                    TELEMETRY.labels(m.get("edge", "unknown")).inc()
                    LAST_TELEMETRY.set(time.time())
        except Exception as e:
            print(f"skipped a message on {msg.topic}: {type(e).__name__}: {e}", flush=True)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="fleet-monitor")
    client.on_connect, client.on_disconnect, client.on_message = on_connect, on_disconnect, on_message
    client.connect(a.broker, 1883)
    client.loop_start()
    print(f"Fleet monitor: board on port {a.port}, event log {a.events}", flush=True)

    next_check = 0.0
    while True:
        if time.monotonic() >= next_check:
            try:
                svc.follow_lifecycle()
            except Exception as e:
                print(f"could not read the release lifecycle: {type(e).__name__}: {e}", flush=True)
            next_check = time.monotonic() + 15
        svc.decide(client)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
