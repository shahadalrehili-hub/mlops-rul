"""Write the Grafana dashboard 'Engine RUL · MLOps Overview' (dashboards/rul-fleet.json, uid rul-fleet).

    python infra/grafana/make_dashboard.py

Provisioned into Grafana from infra/grafana/dashboards (folder MLOps); Grafana reloads it within 30 s.
Three rows: deployment overview, release registry and edge deployments, monitor decisions.
Every value comes from the existing Prometheus metrics; no backend change is needed.
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
GREEN, AMBER, RED, BLUE, PURPLE, GRAY = "green", "#F2A93B", "red", "blue", "purple", "#8E8E8E"
STATUS_COLORS = {"production": GREEN, "canary": AMBER, "ready": AMBER, "candidate": GRAY,
                 "previous": GRAY, "retired": GRAY, "failed": RED}
SOURCES = {"active": ("Active Monitor", BLUE), "shadow": ("Shadow Monitor", PURPLE), "router": ("Router", AMBER)}

panels, ids = [], iter(range(1, 100))


# --- building blocks ----------------------------------------------------------------------------
def target(expr, ref="A", legend="", table=False):
    t = {"datasource": DS, "expr": expr, "refId": ref, "legendFormat": legend, "instant": True, "range": False}
    if table:
        t["format"] = "table"
    return t


def row(title, y):
    panels.append({"id": next(ids), "type": "row", "title": title, "collapsed": False,
                   "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []})


def text_color(name_regex, color):
    """Colour the text of the series whose name matches."""
    return {"matcher": {"id": "byRegexp", "options": name_regex},
            "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": color}}]}


def card(title, x, w, targets, description, text_mode="name", overrides=(), defaults=None):
    """Compact stat card; colour goes on the text, never on the card background."""
    p = {"id": next(ids), "type": "stat", "title": title, "description": description, "datasource": DS,
         "gridPos": {"x": x, "y": 1, "w": w, "h": 4}, "targets": targets,
         "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                     "textMode": text_mode, "colorMode": "value", "graphMode": "none",
                     "justifyMode": "center", "orientation": "auto", "wideLayout": True},
         "fieldConfig": {"defaults": {"color": {"mode": "fixed", "fixedColor": GRAY}, **(defaults or {})},
                         "overrides": list(overrides)}}
    panels.append(p)
    return p


def mapping(values):
    """Value mappings: {raw: (text, colour)}."""
    return [{"type": "value", "options": {k: {"text": t, "color": c, "index": i}
                                          for i, (k, (t, c)) in enumerate(values.items())}}]


def column(name, *props):
    return {"matcher": {"id": "byName", "options": name}, "properties": list(props)}


def hidden(name):
    return column(name, {"id": "custom.hidden", "value": True})


def coloured_text(name, values):
    return column(name, {"id": "mappings", "value": mapping(values)},
                  {"id": "custom.cellOptions", "value": {"type": "color-text"}})


def table(title, x, y, w, h, targets, order, transformations_extra=(), overrides=(), description="", sort=None):
    """Table from instant queries; `order` maps field -> column title, in display order."""
    p = {"id": next(ids), "type": "table", "title": title, "description": description, "datasource": DS,
         "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets,
         "transformations": [*transformations_extra, {"id": "organize", "options": {
             "excludeByName": {}, "indexByName": {f: i for i, f in enumerate(order)}, "renameByName": order}}],
         "options": {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}},
         "fieldConfig": {"defaults": {"custom": {"align": "left", "filterable": False}, "noValue": "No data"},
                         "overrides": list(overrides)}}
    if sort:
        p["options"]["sortBy"] = [{"displayName": sort[0], "desc": sort[1]}]
    panels.append(p)
    return p


def keep_only(*fields):
    """Drop every field of the joined frame except these (Time, __name__, instance, job, values of helper queries)."""
    return {"id": "filterFieldsByName", "options": {"include": {"names": list(fields)}}}


# --- PromQL pieces ------------------------------------------------------------------------------
CANARY = 'fleet_release_status_info{status="canary"}'
MONITOR_UP = 'up{job="fleet-monitor"} == 1'
# edges that report the canary release, per canary version (0 when none has it yet)
UPDATED = (f"(count by (version) (edge_release_info and on(version) {CANARY})"
           f" or group by (version) ({CANARY}) * 0)")
PROGRESS = " or ".join(f'label_replace({UPDATED} == {n}, "progress", "{n} of 3 nodes updated", "", "")'
                       for n in range(4))
OUTCOME = ('label_replace(label_replace(topk(1, fleet_release_status_info{status=~"production|previous|retired|failed"}),'
           ' "outcome", "Promoted to production", "status", "production|previous|retired"),'
           ' "outcome", "Failed", "status", "failed")')


def release_label(expr, out="release", version="version"):
    """'<semver> (v<version>)' as a new label."""
    joined = f'label_join({expr}, "{out}", " (v", "semver", "{version}")'
    return f'label_replace({joined}, "{out}", "$1)", "{out}", "(.+)")'


# --- ROW 1: deployment overview -----------------------------------------------------------------
row("Deployment Overview", 0)

card("Production Release", 0, 5,
     [target('fleet_release_status_info{status="production"}', legend="{{semver}} (v{{version}})"),
      target(f'absent({MONITOR_UP}) or absent(fleet_release_status_info{{status="production"}})', "B",
             "Data unavailable")],
     "The rul-release version with the MLflow alias production",
     overrides=[text_color(r".*\(v\d+\)", GREEN)])

card("Canary Release", 5, 5,
     [target(CANARY, legend="{{semver}} (v{{version}})"),
      target(f"({MONITOR_UP}) and on() (count(fleet_release_status_info) > 0) unless on() count({CANARY})", "B",
             "No active canary"),
      target(f"absent({MONITOR_UP}) or absent(fleet_release_status_info)", "C", "Data unavailable")],
     "Release in canary (its monitor runs in shadow). Read from MLflow through the fleet monitor.",
     overrides=[text_color(r".*\(v\d+\)", AMBER)])

card("Latest Rollout", 10, 5,
     [target(PROGRESS, legend="v{{version}} · {{progress}}"),
      target(f"({OUTCOME}) unless on() count({CANARY})", "B", "v{{version}} · {{outcome}}"),
      target(f"absent({MONITOR_UP}) or absent(fleet_release_status_info)", "C", "Data unavailable")],
     "During a canary: how many edges already report the candidate release. Afterwards: the newest release "
     "that was promoted or failed (releases still candidate or ready do not count). Rollback completion is "
     "not recorded as an event, so a failed rollout shows as Failed.",
     overrides=[text_color(".*nodes updated", AMBER), text_color(".*Failed", RED),
                text_color(".*Promoted to production", GREEN)])

card("MQTT Connection", 15, 5,
     [target("sum(last_over_time(edge_mqtt_connected[15s]))")],
     "Edges connected to the MQTT broker, out of 3 (one missed scrape does not count as a disconnect). "
     "No telemetry: no edge reports at all.",
     text_mode="value",
     defaults={"unit": "suffix: / 3", "decimals": 0, "noValue": "No telemetry",
               "color": {"mode": "thresholds"},
               "thresholds": {"mode": "absolute", "steps": [{"color": RED, "value": None},
                                                             {"color": AMBER, "value": 1},
                                                             {"color": GREEN, "value": 3}]}})

card("Retraining Pending", 20, 4,
     [target("router_retrain_pending")],
     "Yes while a RETRAIN request waits for a free pipeline (decision router)",
     text_mode="value",
     defaults={"mappings": mapping({"0": ("No", GRAY), "1": ("Yes", AMBER)}), "noValue": "Router not reporting",
               "color": {"mode": "fixed", "fixedColor": GRAY}})

# --- ROW 2: release registry & edge deployments --------------------------------------------------
row("Release Registry & Edge Deployments", 5)

table("MLflow Release Registry", 0, 6, 12, 9,
      [target(release_label("fleet_release_status_info"), table=True)],
      {"release": "Release", "status": "Status", "Value": "MLflow version"},
      transformations_extra=[keep_only("release", "status", "Value")],
      overrides=[coloured_text("Status", {s: (s, c) for s, c in STATUS_COLORS.items()}), hidden("MLflow version")],
      sort=("MLflow version", True),
      description="Every rul-release version, newest MLflow version first (semvers can be registered out of order)")

table("Deployed Release by Edge Node", 12, 6, 12, 9,
      [target('max by (edge) (up{job="edges"})', "A", table=True),  # one row per configured edge, even when down
       target(f'max by (edge, release) ({release_label("edge_release_info")})', "B", table=True),
       target("round(sum by (edge) (increase(edge_predictions_total[60s])))", "C", table=True)],
      {"edge": "Edge Node", "release": "Deployed Release", "Value #C": "Predictions in Last 60s"},
      transformations_extra=[{"id": "joinByField", "options": {"byField": "edge", "mode": "outer"}},
                             keep_only("edge", "release", "Value #C")],
      overrides=[column("Predictions in Last 60s", {"id": "decimals", "value": 0},
                        {"id": "custom.align", "value": "right"})],
      sort=("Edge Node", True),
      description="The release each edge reports on its own metrics board (rollout order edge3, edge2, edge1). "
                  "Predictions: increase of the successful prediction counter over 60 s (an estimate).")

# --- ROW 3: monitor decisions & retraining requests ----------------------------------------------
row("Monitor Decisions & Retraining Requests", 15)

MONITOR_EVENTS = 'fleet_event_info{role=~"$source", action=~"$decision", role!="router"}'
ROUTER_EVENTS = 'fleet_event_info{role=~"$source", action=~"$decision", role="router"}'
monitor_events = release_label(f'label_replace({MONITOR_EVENTS}, "event", "$1", "action", "(.+)")',
                               out="monitor_release", version="release")
router_events = (f'label_replace(label_replace({ROUTER_EVENTS}, "event", "RETRAIN request · $1", "outcome", "(.+)"),'
                 f' "monitor_release", "-", "", "")')
in_range = "(({0}) >= $__from <= $__to)"
history = table(
    "Decision & Retraining Request History", 0, 16, 24, 14,
    [target(f"{in_range.format(monitor_events)} or {in_range.format(router_events)}", table=True)],
    {"Value": "Event Time", "role": "Source", "event": "Decision / Event", "reason": "Reason",
     "monitor_release": "Monitor Release", "edge": "Edge Node", "engine": "Engine ID", "sensors": "Sensors",
     "step": "Simulation Step", "outcome": "Request Status"},
    transformations_extra=[keep_only("Value", "role", "event", "reason", "monitor_release", "edge", "engine",
                                     "sensors", "step", "outcome")],
    overrides=[column("Event Time", {"id": "unit", "value": "dateTimeAsIso"}, {"id": "custom.width", "value": 175}),
               coloured_text("Source", {k: v for k, v in SOURCES.items()}),
               column("Source", {"id": "custom.width", "value": 135}),
               column("Decision / Event", {"id": "custom.width", "value": 200}),
               column("Reason", {"id": "custom.cellOptions", "value": {"type": "auto", "wrapText": True}},
                      {"id": "custom.wrapText", "value": True}, {"id": "custom.minWidth", "value": 320}),
               column("Monitor Release", {"id": "custom.width", "value": 130}),
               column("Edge Node", {"id": "custom.width", "value": 95}),
               column("Engine ID", {"id": "custom.width", "value": 105}),
               column("Sensors", {"id": "custom.cellOptions", "value": {"type": "auto", "wrapText": True}},
                      {"id": "custom.wrapText", "value": True}),
               hidden("Simulation Step"), hidden("Request Status")],
    sort=("Event Time", True),
    description="Newest first, within the dashboard time range. Active and shadow decisions stay separate rows; "
                "router rows show what happened to each RETRAIN (pending, sent, duplicate). "
                "Simulation step and request status: Inspect > Data.")
history["options"]["cellHeight"] = "md"

# --- variables scoped to the event table ---------------------------------------------------------
def custom_variable(name, label, options):
    """options: [(text, regex value)]; All matches everything."""
    return {"name": name, "label": label, "type": "custom", "includeAll": True, "allValue": ".*", "multi": False,
            "query": ", ".join(f"{t} : {v}" for t, v in options),
            "current": {"selected": True, "text": "All", "value": "$__all"},
            "options": [], "hide": 0}


variables = [
    custom_variable("source", "Source", [("Active Monitor", "active"), ("Shadow Monitor", "shadow"),
                                         ("Router", "router")]),
    # RETRAIN also matches the router's RETRAIN_REQUEST rows, so a RETRAIN and what became of it show together
    custom_variable("decision", "Decision", [("RETRAIN", "RETRAIN.*"), ("INVESTIGATE", "INVESTIGATE"),
                                             ("RECALIBRATE", "RECALIBRATE"), ("INSPECT ENGINE", "INSPECT ENGINE"),
                                             ("harm_confirmed", "harm_confirmed")]),
]

DESCRIPTIONS = {
    "Production Release":
        "The release designated for production in MLflow. In 2.0.0 (v6), 2.0.0 is the software release number and v6 is its MLflow registry version. During a canary rollout, individual edge nodes may already be running the candidate release.",
    "Canary Release":
        "The release under evaluation during a staged rollout. Its shadow monitor records decisions for review. ‘No active canary’ means no release is currently under evaluation. ‘Data unavailable’ means the dashboard could not verify the current state.",
    "Latest Rollout":
        "During deployment, ‘1 of 3 nodes updated’ means one edge node reports the candidate release. After deployment, this panel shows the recorded outcome: ‘Promoted to production’ or ‘Failed’. Rollback completion is not recorded as a separate event, so a failed rollout is shown as ‘Failed’; the deployment table below shows the release each node is actually running.",
    "MQTT Connection":
        "The number of edge nodes reporting an active connection to the MQTT broker. A value of 3 / 3 means all three nodes are connected. Recent prediction activity for each node appears in the deployment table below.",
    "Retraining Pending":
        "Shows whether a retraining request is waiting for the pipeline to become available. ‘Yes’ means a request is waiting. ‘No’ means the queue is empty, including while an earlier training job is running.",
    "MLflow Release Registry":
        "Lists registered releases and their current lifecycle status. Rows are ordered by MLflow registry version, with the most recently registered release first. A release marked Ready has passed validation and is eligible for deployment.",
    "Deployed Release by Edge Node":
        "The release reported by each edge node, listed in rollout order from edge3 to edge2 to edge1. ‘Predictions in Last 60s’ shows recent inference activity. Zero indicates no predictions were recorded in that interval. ‘No data’ indicates insufficient telemetry.",
    "Decision & Retraining Request History":
        "Records what the fleet monitors detected and how the router handled retraining requests. Active Monitor decisions can trigger action. Shadow Monitor decisions are recorded for evaluation. Router events show whether a retraining request was queued, sent to Jenkins, or identified as a duplicate.",
}
for p in panels:  # the text behind each panel's info icon
    if p["title"] in DESCRIPTIONS:
        p["description"] = DESCRIPTIONS[p["title"]]

dashboard = {
    "uid": "rul-fleet", "title": "Engine RUL · MLOps Overview", "tags": ["mlops", "rul"],
    "timezone": "browser", "refresh": "10s", "time": {"from": "now-6h", "to": "now"},
    "schemaVersion": 39, "version": 2, "editable": True, "graphTooltip": 0,
    "templating": {"list": variables}, "panels": panels,
}
out = Path(__file__).resolve().parent / "dashboards" / "rul-fleet.json"
out.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {out} ({len(panels)} panels)")
