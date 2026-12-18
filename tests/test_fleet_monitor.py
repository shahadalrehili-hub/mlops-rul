"""The live fleet monitor makes the same decisions as Abeer's offline monitor on the same fleet."""
import numpy as np
import pandas as pd
import pytest

from fleet.monitor import FleetHistory, FleetMonitor, telemetry_row
from p7 import closed_loop as CL, config as C, models as M, monitor_store as MS, stream as S
from tests.conftest import RELEASE


def telemetry(row, pred):
    return dict(time_step=int(row.step), engine_id=int(row.engine), flight=int(row.cycle), predicted_rul=float(pred),
                edge="edge1", settings={k: float(getattr(row, k)) for k in C.SETTINGS},
                sensors={f"{k}_{C.SYM[k]}": float(getattr(row, k)) for k in C.SENSORS})


def test_telemetry_becomes_a_row_in_abeers_column_names(sample_lines):
    import json
    t = dict(json.loads(sample_lines[0]), predicted_rul=120.5, edge="edge1")
    row = telemetry_row(t)
    assert row["unit"] == t["engine_id"] and row["step"] == t["time_step"] and row["cycle"] == t["flight"]
    assert row["s4"] == t["sensors"]["s4_T50"] and row["op3"] == t["settings"]["op3"]
    assert row["pred"] == 120.5 and row["edge"] == "edge1"


@pytest.mark.data
def test_live_decisions_match_the_offline_monitor(data_dir):
    model, mon = M.load_deployed(RELEASE), MS.load(RELEASE / "monitor_v1")
    pools = {fd: S.engine_pool(data_dir, fd, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    sd = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    df, t0 = S.build("conditions", pools, 0, sd)
    offline = {(e["action"], e.get("engine"), e["step"]) for e in MS.decide(mon, CL.prepare(df, t0, 0, model, mon["pipe"]))}

    d = df.rename(columns={"engine": "unit"})
    order = np.lexsort((d.step.to_numpy(), d.unit.to_numpy()))
    pred = np.empty(len(df))
    pred[order] = model.predict_df(d.iloc[order])
    live_rows = df[df.step >= 0]
    end = live_rows.assign(end=live_rows.cycle + live_rows.rul).groupby("engine").agg(end=("end", "first"),
                                                                                      at=("label_step", "first"))
    history = FleetHistory()
    fleet = FleetMonitor(history, mon, 1, "1.0.0")
    events = []
    for step, group in df.assign(pred=pred).groupby("step", sort=True):  # flight by flight, as the edges send it
        for row in group.itertuples(index=False):
            history.add(telemetry(row, row.pred))
        for engine, r in end[end["at"] == step].iterrows():
            history.add_label(engine, r["end"], step)
        if step >= 0 and step % 25 == 0:
            events += fleet.new_events()
    events += fleet.new_events()

    live = {(e["action"], e["engine"], e["step"]) for e in events}
    assert live == offline
    assert ("RETRAIN", None, 267) in live


def test_history_starts_over_for_a_new_fleet_run(sample_lines):
    import json
    history = FleetHistory()
    fleet = FleetMonitor(history, mon=None, version=1, semver="1.0.0")
    for line in sample_lines:
        history.add(dict(json.loads(line), predicted_rul=100.0))
    fleet.reported.add(("RETRAIN", None, 267))
    history.reset()
    assert history.rows == [] and history.generation == 1
    assert fleet.new_events() == [] and fleet.reported == set()


def test_events_become_labels_for_the_decision_history_table():
    from fleet.service import event_labels
    decision = dict(ts=1.0, action="RETRAIN", step=267, engine=None, edge=None, sensors=["s2 (T24)", "s3 (T30)"],
                    reason="3 engines changed the same way", role="shadow", release_version=4, semver="1.2.0")
    labels = event_labels(decision)
    assert labels["role"] == "shadow" and labels["release"] == "4" and labels["engine"] == "-"
    assert labels["sensors"] == "s2 (T24), s3 (T30)"
    request = dict(ts=2.0, action="RETRAIN_REQUEST", outcome="sent", step=267, release_version=1, role="router",
                   reason="Jenkins retrain started on FD001 + FD002")
    assert event_labels(request)["outcome"] == "sent" and event_labels(request)["semver"] == "-"
