"""Write the Grafana dashboard 'RUL fleet: releases, edges and decisions' (dashboards/rul-fleet.json).

    python infra/grafana/make_dashboard.py

Provisioned into Grafana from infra/grafana/dashboards (folder MLOps).
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
ROLE_COLORS = {"active": "blue", "shadow": "purple", "router": "orange"}
STATUS_COLORS = {"production": "green", "canary": "yellow", "ready": "blue", "candidate": "text",
                 "previous": "semi-dark-green", "failed": "red", "retired": "text"}
panels, next_id = [], iter(range(1, 100))


def target(expr, legend="", instant=False, table=False):
    t = {"datasource": DS, "expr": expr, "refId": "A", "legendFormat": legend}
    if instant:
        t.update(instant=True, range=False)
    if table:
        t["format"] = "table"
    return t


def panel(kind, title, x, y, w, h, targets, description="", **extra):
    p = {"id": next(next_id), "type": kind, "title": title, "description": description, "datasource": DS,
         "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets,
         "fieldConfig": {"defaults": {}, "overrides": []}, "options": {}}
    for key, value in extra.items():
        p[key] = value
    panels.append(p)
    return p


def row(title, y):
    panels.append({"id": next(next_id), "type": "row", "title": title, "collapsed": False,
                   "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []})


def text_mappings(colors):
    return [{"type": "value", "options": {k: {"color": c, "index": i} for i, (k, c) in enumerate(colors.items())}}]


def stat(title, x, y, w, expr, legend="", description="", name=False, no_value="-", thresholds=None, unit=None):
    p = panel("stat", title, x, y, w, 4, [target(expr, legend, instant=True)], description)
    p["options"] = {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "textMode": "name" if name else "value", "colorMode": "background" if thresholds else "none",
                    "graphMode": "none", "justifyMode": "center"}
    d = p["fieldConfig"]["defaults"]
    d["noValue"] = no_value
    if thresholds:
        d["thresholds"] = {"mode": "absolute", "steps": thresholds}
    if unit:
        d["unit"] = unit
    return p


def series(title, x, y, w, expr, legend, unit=None, description=""):
    p = panel("timeseries", title, x, y, w, 8, [target(expr, legend)], description)
    p["fieldConfig"]["defaults"] = {"custom": {"lineWidth": 2, "fillOpacity": 10}, **({"unit": unit} if unit else {})}
    p["options"] = {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}}
    return p


def table(title, x, y, w, h, expr, columns, sort=None, description="", overrides=()):
    """Instant query shown as a table with the given label columns, in order, renamed."""
    p = panel("table", title, x, y, w, h, [target(expr, instant=True, table=True)], description)
    keep = {c: i for i, c in enumerate(columns)}
    p["transformations"] = [{"id": "organize", "options": {
        "excludeByName": {f: True for f in ("Time", "__name__", "instance", "job")},
        "indexByName": keep, "renameByName": columns}}]
    p["options"] = {"showHeader": True, "cellHeight": "sm"}
    if sort:
        p["options"]["sortBy"] = [{"displayName": sort[0], "desc": sort[1]}]
    p["fieldConfig"]["overrides"] = list(overrides)
    return p


def colour_column(name, colors):
    return {"matcher": {"id": "byName", "options": name}, "properties": [
        {"id": "mappings", "value": text_mappings(colors)},
        {"id": "custom.cellOptions", "value": {"type": "color-text"}}]}


# --- releases ---------------------------------------------------------------------------------
row("Releases", 0)
stat("Production release", 0, 1, 5, 'fleet_monitor_release_info{role="active"}', "{{semver}} (v{{version}})",
     "Release whose monitor is active (MLflow alias production)", name=True)
stat("Canary release (shadow monitor)", 5, 1, 5, 'fleet_monitor_release_info{role="shadow"}', "{{semver}} (v{{version}})",
     "Release in canary; its monitor runs in shadow, its decisions are only recorded", name=True, no_value="none")
stat("Edges connected to MQTT", 10, 1, 5, "sum(edge_mqtt_connected)", description="Out of 3 edges",
     thresholds=[{"color": "red", "value": None}, {"color": "orange", "value": 1}, {"color": "green", "value": 3}])
stat("RETRAIN waiting", 15, 1, 4, "router_retrain_pending", description="1 while a RETRAIN request waits for a free pipeline",
     no_value="0", thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 1}])
stat("Fleet time step decided", 19, 1, 5, 'fleet_monitor_decided_step{role="active"}',
     description="Latest time step the active monitor has decided on")

table("Release lifecycle (MLflow)", 0, 5, 9, 8, "fleet_release_status_info",
      {"version": "Version", "semver": "Release", "status": "Status", "Value": "v"}, sort=("v", True),
      description="Every rul-release version and its state", overrides=[
          colour_column("Status", STATUS_COLORS),
          {"matcher": {"id": "byName", "options": "v"}, "properties": [{"id": "custom.hidden", "value": True}]}])
table("Release on each edge", 9, 5, 7, 8, "edge_release_info",
      {"edge": "Edge", "semver": "Release", "version": "Version", "Value": "v"}, sort=("Edge", False),
      description="What each edge reports on its own metrics board", overrides=[
          {"matcher": {"id": "byName", "options": "v"}, "properties": [{"id": "custom.hidden", "value": True}]}])
bars = panel("bargauge", "Monitor decisions", 16, 5, 8, 8,
             [target("sum by (action, role) (fleet_decisions_total)", "{{action}} ({{role}})", instant=True)],
             "Decisions since the fleet monitor started, by type and monitor role")
bars["options"] = {"orientation": "horizontal", "displayMode": "basic", "showUnfilled": True,
                   "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}
bars["fieldConfig"]["defaults"] = {"decimals": 0, "min": 0}

# --- edges --------------------------------------------------------------------------------------
row("Edges", 13)
series("Predictions per second", 0, 14, 8, "sum by (edge) (rate(edge_predictions_total[1m]))", "{{edge}}", "short")
series("Prediction errors per minute", 8, 14, 8, "sum by (edge) (rate(edge_errors_total[5m])) * 60", "{{edge}}", "short",
       "Readings that did not produce a finite remaining life")
series("Prediction time p95", 16, 14, 8,
       "histogram_quantile(0.95, sum by (edge, le) (rate(edge_prediction_seconds_bucket[5m])))", "{{edge}}", "s")
series("Seconds since the last reading", 0, 22, 8, "time() - edge_last_message_timestamp_seconds", "{{edge}}", "s",
       "Fresh activity: grows when an edge stops receiving readings")
series("Telemetry reaching the fleet monitor", 8, 22, 8, "sum by (edge) (rate(fleet_telemetry_total[1m]))", "{{edge}}",
       "short", "Messages per second forwarded by each edge")
series("Monitor decision run time", 16, 22, 8, "fleet_monitor_decide_seconds", "{{role}}", "s",
       "Time the active and shadow monitors take to decide on the fleet history")

# --- decision history ---------------------------------------------------------------------------
row("Decision history", 30)
history = table("Decisions and RETRAIN requests", 0, 31, 24, 12, "fleet_event_info",
                {"Value": "When", "role": "Monitor", "action": "Decision", "outcome": "Request",
                 "release": "Release (v)", "semver": "Monitor release", "engine": "Engine", "edge": "Edge",
                 "step": "Time step", "sensors": "Sensors", "reason": "Reason"},
                sort=("When", True),
                description="From the event log: active and shadow monitor decisions, and what the decision router "
                            "did with each RETRAIN (pending, sent, duplicate)",
                overrides=[colour_column("Monitor", ROLE_COLORS),
                           {"matcher": {"id": "byName", "options": "When"},
                            "properties": [{"id": "unit", "value": "dateTimeAsIso"}, {"id": "custom.width", "value": 170}]},
                           {"matcher": {"id": "byName", "options": "Sensors"},
                            "properties": [{"id": "custom.width", "value": 260}]}])

dashboard = {
    "uid": "rul-fleet", "title": "RUL fleet: releases, edges and decisions", "tags": ["mlops", "rul"],
    "timezone": "browser", "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
    "schemaVersion": 39, "version": 1, "editable": True, "panels": panels,
}
out = Path(__file__).resolve().parent / "dashboards" / "rul-fleet.json"
out.write_text(json.dumps(dashboard, indent=2) + "\n", encoding="utf-8")
print(f"wrote {out} ({len(panels)} panels)")
