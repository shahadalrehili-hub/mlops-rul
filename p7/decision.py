"""Decision layer: turn the monitors' signals into ONE action per situation.

Signals
  sensor health   per engine, the robust majority model + CUSUM names the sensors that disagree
                  with the others (p7/sensor_health.py)
  PSI on twin residuals   fleet-level: the incoming data changed (p7/drift.py)
  DDM per engine  model errors, available only when an engine fails (harm confirmed, late)

Rules (all three numbers chosen on development streams, seeds 10-12, never on the test seeds 0-4)
  K = 3   an engine with 1..K flagged sensors has a SENSOR problem; more than K means its behaviour
          changed (a single sensor cannot move many sensors; the monitor was tested with up to 3
          simultaneous sensor faults)
  H = 20  RECALIBRATE is issued only after the engine has stayed in the 1..K state for H flights
          (at the start of a new fault mode one engine can look like a single faulty sensor)
  R = 3   RETRAIN is issued when R engines have changed behaviour
Actions
  INVESTIGATE   first fleet-level PSI-on-residuals alarm (early warning, no action yet)
  RECALIBRATE   engine + sensor names; do not retrain the model
  RETRAIN       fleet behaviour changed -> trigger the retraining pipeline (colleague's part)
  harm_confirmed  attached when DDM per engine has alarmed (labels arrived)
Expected (the test): none -> nothing; conditions, fault_mode, conditions_fault -> RETRAIN; sensor_* -> RECALIBRATE,
no RETRAIN.
"""
import json
import numpy as np
import pandas as pd
from . import config as C, sensor_health as SH

K, H, R = 3, 20, 3
EXPECTED = {"none": "nothing", "conditions": "RETRAIN", "fault_mode": "RETRAIN", "conditions_fault": "RETRAIN",
            "sensor_drift": "RECALIBRATE", "sensor_stuck": "RECALIBRATE", "sensor_spikes": "RECALIBRATE"}


class Decider:
    def __init__(self, robust, limit, sensors):
        self.rob, self.lim, self.sensors = robust, limit, sensors
        self.sym = [C.SYM[s] for s in sensors]

    def events(self, st, alarms):
        df = st["df"]; order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
        r = self.rob.residuals(st["sm"][order]); cs = np.empty_like(r)
        cs[order] = SH.cusum_max(r, df.unit.to_numpy()[order])
        F = pd.DataFrame(cs > self.lim).groupby(df.unit.to_numpy()).cummax().to_numpy()   # once flagged, stays
        n = F.sum(1); ev = []
        changed = []
        for u in np.unique(df.unit):
            idx = np.where(df.unit.to_numpy() == u)[0]; idx = idx[np.argsort(df.step.to_numpy()[idx])]
            nn = n[idx]; steps = df.step.to_numpy()[idx]
            big = np.where(nn > K)[0]
            if len(big):
                changed.append(int(steps[big[0]]))
            ok = (nn >= 1) & (nn <= K)
            for i in range(H, len(nn)):
                if ok[i - H:i + 1].all():
                    ev.append(dict(step=int(steps[i]), action="RECALIBRATE", engine=int(u), joined=int(steps[0]),
                                   after=bool(df.after.iloc[idx[0]]), fault=df.fault.iloc[idx[0]],
                                   sensors=[f"{self.sensors[j]} ({self.sym[j]})" for j in np.where(F[idx[i]])[0]]))
                    break
        changed.sort()
        if len(changed) >= R:
            ev.append(dict(step=changed[R - 1], action="RETRAIN", reason=f"{R} engines with more than {K} sensors changed"))
        psi = alarms.get(("PSI on residuals", "none needed"), [])
        if psi:
            ev.append(dict(step=int(psi[0]), action="INVESTIGATE", reason="fleet data changed (PSI on twin residuals)"))
        ddm = alarms.get(("DDM", "delayed, per engine"), [])
        if ddm:
            ev.append(dict(step=int(ddm[0]), action="harm_confirmed", reason="DDM on engine errors (labels at failure)"))
        return sorted(ev, key=lambda e: e["step"])


def score(sc, seed, st, ev):
    t0 = st["t0"]; df = st["df"]
    rt = [e["step"] for e in ev if e["action"] == "RETRAIN"]
    rec = [e for e in ev if e["action"] == "RECALIBRATE"]
    eng = df.groupby("unit").agg(after=("after", "first"), fault=("fault", "first"))
    faulty = eng[eng.after & (eng.fault != "")].index if sc.startswith("sensor") else []
    healthy_n = int(len(eng) - len(faulty)) if sc.startswith("sensor") else len(eng)
    rec_f = [e for e in rec if e["engine"] in set(faulty)]
    rec_ok = [e for e in rec_f if any(s.startswith(C.FAULT_SENSOR + " ") for s in e["sensors"])]
    rec_wrong = [e for e in rec if e["engine"] not in set(faulty)]
    exp = EXPECTED[sc]
    retrain_after = any(t >= t0 for t in rt); retrain_before = any(t < t0 for t in rt)
    if exp == "RETRAIN":
        correct = retrain_after and not retrain_before
    elif exp == "RECALIBRATE":
        correct = (not rt) and len(rec_ok) > 0
    else:
        correct = not rt
    return dict(scenario=sc, seed=seed, expected=exp, correct=correct,
                retrain_issued=bool(rt), retrain_before_change=retrain_before,
                retrain_delay=(min(t for t in rt if t >= t0) - t0) if retrain_after else np.nan,
                faulty_engines=len(faulty), faulty_engines_recalibrated=len(rec_ok) / len(faulty) if len(faulty) else np.nan,
                recal_delay_flights=float(np.median([e["step"] - e["joined"] for e in rec_ok])) if rec_ok else np.nan,
                wrong_recalibrate_alerts=len(rec_wrong), engines_without_injected_fault=healthy_n,
                wrong_recal_rate=len(rec_wrong) / healthy_n if healthy_n else np.nan,
                investigate_delay=next((e["step"] - t0 for e in ev if e["action"] == "INVESTIGATE" and e["step"] >= t0), np.nan),
                harm_confirmed=any(e["action"] == "harm_confirmed" for e in ev))


def summarise(rows, out, demo_events):
    d = pd.DataFrame(rows); d.to_csv(out / "decision_runs.csv", index=False)
    s = (d.groupby(["scenario", "expected"], sort=False)
         .agg(correct=("correct", "mean"), retrain_issued=("retrain_issued", "mean"), retrain_delay=("retrain_delay", "mean"),
              faulty_engines_recalibrated=("faulty_engines_recalibrated", "mean"), recal_delay_flights=("recal_delay_flights", "mean"),
              wrong_recal_rate=("wrong_recal_rate", "mean"), investigate_delay=("investigate_delay", "mean"),
              harm_confirmed=("harm_confirmed", "mean"), runs=("seed", "size")).round(3).reset_index())
    s.to_csv(out / "decision_summary.csv", index=False)
    with open(out / "decisions_seed0.jsonl", "w", encoding="utf-8") as f:
        for sc, ev in demo_events.items():
            for e in ev:
                f.write(json.dumps(dict(scenario=sc, **e)) + "\n")
    (out / "decision_rules.json").write_text(json.dumps(dict(K=K, H=H, R=R, chosen_on="development seeds 10-12",
                                                             tested_on="seeds 0-4", expected=EXPECTED), indent=2), encoding="utf-8")
    return s