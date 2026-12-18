"""Decision router: the fleet monitor's RETRAIN decision starts the Jenkins retrain job, once and safely.

    python -m fleet.router --new-data FD002        # needs JENKINS_USER and JENKINS_TOKEN (API token)

Only the active monitor's RETRAIN acts (topic fleet/events/active); shadow decisions never do.
INVESTIGATE, RECALIBRATE, INSPECT ENGINE and harm_confirmed are recorded by the fleet monitor only.

A RETRAIN becomes a request. A request
  - is a duplicate (recorded, never sent) when the production release already has one: one automatic
    retrain per production release; a new release brings a new monitor and its own RETRAIN
  - stays pending while a retrain or rollout runs in Jenkins, a release is in canary,
    or the labelled data of the new kind is not available yet
  - is sent to Jenkins (job 'retrain', Build with Parameters) as soon as nothing blocks it
Requests are kept in a state file, so a restart neither forgets nor repeats them.
--new-data names the labelled data set the RETRAIN refers to (in the simulation, the subset the
scenario's new engines come from; Abeer's retrain_new.py trains on FD001 + that set).
"""
import argparse
import base64
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import paho.mqtt.client as mqtt
from prometheus_client import Counter, Gauge, start_http_server

REQUESTS = Counter("router_retrain_requests", "RETRAIN requests by outcome", ["outcome"])
PENDING = Gauge("router_retrain_pending", "1 while a RETRAIN request waits")


class Jenkins:
    def __init__(self, url, user, token):
        self.url = url.rstrip("/")
        self.auth = "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode()

    def _call(self, path, data=None):
        req = urllib.request.Request(self.url + path, data=data, headers={"Authorization": self.auth})
        with urllib.request.urlopen(req, timeout=10) as r:
            body = r.read()
            return json.loads(body) if body else {}

    def busy(self, job):
        info = self._call(f"/job/{job}/api/json?tree=inQueue,lastBuild[building]")
        return bool(info.get("inQueue") or (info.get("lastBuild") or {}).get("building"))

    def build(self, job, params):
        self._call(f"/job/{job}/buildWithParameters?" + urllib.parse.urlencode(params), data=b"")


class Router:
    """Request bookkeeping and the rules above; Jenkins, MLflow and the data check are passed in."""

    def __init__(self, state_file, jenkins, canary_running, data_ready, new_data, record=print):
        self.state_file, self.jenkins, self.new_data = Path(state_file), jenkins, new_data
        self.canary_running, self.data_ready, self.record = canary_running, data_ready, record
        self.requests = json.loads(self.state_file.read_text()) if self.state_file.exists() else []
        self.lock = threading.Lock()

    def save(self):
        self.state_file.write_text(json.dumps(self.requests, indent=1))

    def on_event(self, event):
        if event.get("action") != "RETRAIN" or event.get("role") != "active":
            return
        with self.lock:
            release = event["release_version"]
            if any(r["release_version"] == release for r in self.requests):
                REQUESTS.labels("duplicate").inc()
                self.record("RETRAIN_REQUEST", "duplicate", event, "the production release already has a retrain request")
                return
            self.requests.append(dict(release_version=release, step=event["step"], status="pending",
                                      received=time.time(), reason=event.get("reason", "")))
            self.save()
            REQUESTS.labels("received").inc()
            self.record("RETRAIN_REQUEST", "pending", event, "waiting for a free pipeline")
        self.tick()

    def blockers(self):
        out = [f"Jenkins job '{job}' is running" for job in ("retrain", "rollout") if self.jenkins.busy(job)]
        if self.canary_running():
            out.append("a release is in canary")
        if not self.data_ready(self.new_data):
            out.append(f"labelled data {self.new_data} not available yet")
        return out

    def tick(self):
        """Send the waiting request if nothing blocks it."""
        with self.lock:
            waiting = [r for r in self.requests if r["status"] == "pending"]
            PENDING.set(1 if waiting else 0)
            if not waiting:
                return
            r = waiting[0]
            blocked = self.blockers()
            if blocked:
                if r.get("blocked") != blocked:
                    r["blocked"] = blocked
                    self.save()
                    self.record("RETRAIN_REQUEST", "pending", r, "; ".join(blocked))
                return
            trigger = f"fleet monitor RETRAIN at step {r['step']} (release v{r['release_version']})"
            self.jenkins.build("retrain", {"NEW_DATA": self.new_data, "TRIGGER": trigger})
            r.update(status="sent", sent=time.time(), blocked=[])
            self.save()
            PENDING.set(0)
            REQUESTS.labels("sent").inc()
            self.record("RETRAIN_REQUEST", "sent", r, f"Jenkins retrain started on FD001 + {self.new_data}")


def main():
    import mlflow
    from mlflow import MlflowClient

    ap = argparse.ArgumentParser()
    ap.add_argument("--new-data", default="FD002", choices=["FD002", "FD003", "FD004"])
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", os.path.expanduser("~/mlops-data/raw")))
    ap.add_argument("--state", default=os.path.expanduser("~/mlops-data/router_state.json"))
    ap.add_argument("--events", default=os.path.expanduser("~/mlops-data/fleet_events.jsonl"))
    ap.add_argument("--jenkins", default=os.environ.get("JENKINS_URL", "http://localhost:8080"))
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()
    if not os.environ.get("JENKINS_USER") or not os.environ.get("JENKINS_TOKEN"):
        raise SystemExit("set JENKINS_USER and JENKINS_TOKEN (a Jenkins API token)")

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()

    def canary_running():
        return any(v.tags.get("status") == "canary" for v in client.search_model_versions("name = 'rul-release'"))

    def data_ready(fd):
        return (Path(a.data) / f"train_{fd}.txt").exists()

    def record(action, outcome, ref, reason):
        event = dict(ts=round(time.time(), 3), action=action, outcome=outcome, step=ref.get("step"),
                     release_version=ref.get("release_version"), role="router", reason=reason)
        with open(a.events, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        print(f"[router] RETRAIN from v{event['release_version']} step {event['step']}: {outcome} - {reason}", flush=True)

    jenkins = Jenkins(a.jenkins, os.environ["JENKINS_USER"], os.environ["JENKINS_TOKEN"])
    router = Router(a.state, jenkins, canary_running, data_ready, a.new_data, record)
    start_http_server(a.port)

    def on_connect(c, userdata, flags, reason_code, properties):
        c.subscribe("fleet/events/active", qos=1)
        print(f"Connected to the broker; listening on fleet/events/active (new data: {a.new_data})", flush=True)

    def on_message(c, userdata, msg):
        try:
            router.on_event(json.loads(msg.payload))
        except Exception as e:
            print(f"could not handle an event: {type(e).__name__}: {e}", flush=True)

    mq = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="decision-router")
    mq.on_connect, mq.on_message = on_connect, on_message
    mq.connect(a.broker, 1883)
    mq.loop_start()
    while True:
        try:
            router.tick()
        except Exception as e:  # Jenkins or MLflow briefly unreachable: try again next time
            print(f"could not check the pipeline: {type(e).__name__}: {e}", flush=True)
        time.sleep(15)


if __name__ == "__main__":
    main()
