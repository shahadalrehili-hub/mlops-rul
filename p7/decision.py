import json
import numpy as np
import pandas as pd
from . import config as C, sensor_health as SH

K, H, R = 3, 20, 3
SHARE = 0.5
EXPECTED = {"none": "nothing", "conditions": "RETRAIN", "fault_mode": "RETRAIN", "conditions_fault": "RETRAIN",
            "sensor_drift": "RECALIBRATE", "sensor_stuck": "RECALIBRATE", "sensor_spikes": "RECALIBRATE",
            "sensor_multi": "INSPECT ENGINE"}
LEFT = {"le60": (0, 60), "61_100": (61, 100), "gt100": (101, 10 ** 6)}


def frozen(raw, units, run=H):
    same = np.vstack([np.zeros((1, raw.shape[1]), bool), raw[1:] == raw[:-1]])
    same[np.r_[True, units[1:] != units[:-1]]] = False
    count = np.zeros(raw.shape, int)
    for i in range(1, len(raw)):
        count[i] = np.where(same[i], count[i - 1] + 1, 0)
    hit = count >= run - 1
    return pd.DataFrame(hit).groupby(units).cummax().to_numpy()


def overlap(a, b):
    return len(a & b) / max(len(a), len(b)) if a and b else 0.0


class Decider:
    def __init__(self, robust, limit, sensors, R_engines=R, check_frozen=True, share=SHARE):
        self.rob, self.lim, self.sensors = robust, limit, sensors
        self.sym = [C.SYM[s] for s in sensors]
        self.R, self.check_frozen, self.share = R_engines, check_frozen, share

    def flags(self, st, with_residuals=False):
        df = st["df"]
        order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
        u = df.unit.to_numpy()[order]
        stuck = frozen(df[self.sensors].to_numpy(dtype=float)[order], u) if self.check_frozen else None
        seg = u
        if stuck is None or not stuck.any():
            r = self.rob.residuals(st["sm"][order])
        else:
            r = self.rob.residuals(st["sm"][order], mask=stuck)
            seg = u * 10000 + pd.Series(stuck.any(1)).groupby(u).cummax().to_numpy().astype(int)
        F = SH.cusum_max(r, seg) > self.lim
        if stuck is not None:
            F = F | stuck
        out = np.empty_like(F)
        out[order] = pd.DataFrame(F).groupby(seg).cummax().to_numpy()
        if not with_residuals:
            return out
        res = np.empty_like(r)
        res[order] = r
        return out, res

    def changed(self, st, F=None, res=None):
        if F is None:
            F, res = self.flags(st, with_residuals=True)
        df = st["df"]
        n = F.sum(1)
        out = []
        for u in np.unique(df.unit):
            idx = np.where(df.unit.to_numpy() == u)[0]
            idx = idx[np.argsort(df.step.to_numpy()[idx])]
            big = n[idx] > K
            held = [i for i in range(H, len(idx)) if big[i - H:i + 1].all()]
            if held:
                i = held[0]
                sens = np.where(F[idx[i]])[0]
                sign = np.sign(res[idx[i - H:i + 1]][:, sens].mean(0))
                out.append((int(df.step.to_numpy()[idx[i]]), int(u), frozenset(zip(sens.tolist(), sign.astype(int).tolist()))))
        return sorted(out)

    def similar_group(self, changed):
        return max((sum(overlap(a, b) >= self.share for _, _, b in changed) for _, _, a in changed), default=0)

    def changed_engines(self, st):
        return self.similar_group(self.changed(st))

    def calibrate_R(self, streams):
        self.R = max(R, max(self.changed_engines(s) for s in streams) + 1)
        return self.R

    def events(self, st, alarms):
        df = st["df"]
        F, res = self.flags(st, with_residuals=True)
        n = F.sum(1)
        ev = []
        for u in np.unique(df.unit):
            idx = np.where(df.unit.to_numpy() == u)[0]
            idx = idx[np.argsort(df.step.to_numpy()[idx])]
            nn = n[idx]
            steps = df.step.to_numpy()[idx]
            ok = (nn >= 1) & (nn <= K)
            for i in range(H, len(nn)):
                if ok[i - H:i + 1].all():
                    ev.append(dict(step=int(steps[i]), action="RECALIBRATE", engine=int(u), joined=int(steps[0]),
                                   after=bool(df.after.iloc[idx[0]]), fault=df.fault.iloc[idx[0]],
                                   sensors=[f"{self.sensors[j]} ({self.sym[j]})" for j in np.where(F[idx[i]])[0]]))
                    break
        changed = self.changed(st, F, res)
        first = df.groupby("unit").agg(joined=("step", "min"), after=("after", "first"), fault=("fault", "first"))
        retrain, pattern = None, None
        for k, (step, u, sig) in enumerate(changed):
            if sum(overlap(sig, b) >= self.share for _, _, b in changed[:k + 1]) >= self.R:
                retrain, pattern = step, sig
                ev.append(dict(step=step, action="RETRAIN",
                               reason=f"{self.R} engines changed the same way (more than {K} sensors)",
                               sensors=[f"{self.sensors[j]} ({self.sym[j]})" for j, _ in sorted(sig)]))
                break
        for step, u, sig in changed:
            if retrain is None or step < retrain or overlap(sig, pattern) < self.share:
                ev.append(dict(step=step, action="INSPECT ENGINE", engine=u, joined=int(first.joined[u]),
                               after=bool(first.after[u]), fault=first.fault[u],
                               sensors=[f"{self.sensors[j]} ({self.sym[j]})" for j, _ in sorted(sig)]))
        psi = alarms.get(("PSI on residuals", "none needed"), [])
        if psi:
            ev.append(dict(step=int(psi[0]), action="INVESTIGATE", reason="fleet data changed (PSI on twin residuals)"))
        ddm = alarms.get(("DDM", "delayed, per engine"), [])
        if ddm:
            ev.append(dict(step=int(ddm[0]), action="harm_confirmed", reason="DDM on engine errors (labels at failure)"))
        return sorted(ev, key=lambda e: e["step"])


def score(sc, seed, st, ev):
    t0 = st["t0"]
    df = st["df"]
    sensor = st.get("fault_sensor", C.FAULT_SENSOR)
    rt = [e["step"] for e in ev if e["action"] == "RETRAIN"]
    if "bad" not in df:
        df = df.assign(bad="")
    eng = df.groupby("unit").agg(joined=("step", "min"), flights=("step", "size"), after=("after", "first"),
                                 fault=("fault", "first"), onset=("onset", "first"), bad=("bad", "first"))
    faulty = set(eng[eng.after & (eng.fault != "")].index) if sc.startswith("sensor") else set()
    start = (eng.joined + eng.onset.clip(lower=0)).to_dict()
    alerts = [e for e in ev if e["action"] in ("RECALIBRATE", "INSPECT ENGINE")]

    def right(e):
        if e["engine"] not in faulty or e["step"] < start[e["engine"]]:
            return False
        if sc == "sensor_multi":
            return e["action"] == "INSPECT ENGINE"
        return e["action"] == "RECALIBRATE" and any(x.startswith(sensor + " ") for x in e["sensors"])

    good = [e for e in alerts if right(e)]
    exp = EXPECTED[sc]
    healthy = set(eng.index) - faulty
    until = min(rt) if exp == "RETRAIN" and rt else np.inf
    alerted_healthy = {e["engine"] for e in alerts if e["engine"] in healthy and e["step"] < until}
    rec_good = [e for e in good if e["action"] == "RECALIBRATE"]
    caught = {e["engine"] for e in good}
    recal = {e["engine"]: e for e in alerts if e["engine"] in faulty and e["action"] == "RECALIBRATE"
             and e["step"] >= start[e["engine"]]}
    instead = [u for u in recal if u not in caught] if sc == "sensor_multi" else []
    named = [u for u in instead if any(x.split(" ")[0] in eng.bad[u].split(",") for x in recal[u]["sensors"])]
    left = (eng.flights - eng.onset).to_dict()
    per_left = {}
    for key, (lo, hi) in LEFT.items():
        f = [u for u in faulty if lo <= left[u] <= hi]
        per_left[f"faulty_{key}"] = len(f)
        per_left[f"caught_{key}"] = len(caught.intersection(f))
    retrain_after = any(t >= t0 for t in rt)
    retrain_before = any(t < t0 for t in rt)
    if exp == "RETRAIN":
        correct = retrain_after and not retrain_before
    elif exp in ("RECALIBRATE", "INSPECT ENGINE"):
        correct = (not rt) and len(good) > 0
    else:
        correct = not rt
    n_f, n_h = len(faulty), len(healthy)
    return dict(scenario=sc, seed=seed, fold=st.get("fold", ""), fault_sensor=sensor, expected=exp, correct=correct,
                retrain_issued=bool(rt), retrain_before_change=retrain_before,
                retrain_delay=(min(t for t in rt if t >= t0) - t0) if retrain_after else np.nan,
                faulty_engines=n_f, healthy_engines=n_h,
                faulty_caught=len(caught) / n_f if n_f else np.nan,
                alert_precision=len(good) / len(alerts) if alerts and n_f else np.nan,
                healthy_alerted=len(alerted_healthy) / n_h if n_h else np.nan,
                engine_alerts=len(alerts),
                recal_delay_flights=float(np.median([e["step"] - start[e["engine"]] for e in rec_good])) if rec_good else np.nan,
                investigate_delay=next((e["step"] - t0 for e in ev if e["action"] == "INVESTIGATE" and e["step"] >= t0), np.nan),
                harm_confirmed=any(e["action"] == "harm_confirmed" for e in ev),
                recalibrate_instead=len(instead) / n_f if sc == "sensor_multi" and n_f else np.nan,
                recalibrate_named_failed=len(named) / len(instead) if instead else np.nan, **per_left)


def by_left(d):
    d = d[d.scenario.str.startswith("sensor")]
    out = []
    for sc, g in d.groupby("scenario", sort=False):
        for key, (lo, hi) in LEFT.items():
            n = int(g[f"faulty_{key}"].sum())
            out.append(dict(scenario=sc, flights_after_onset=f"{lo}-{hi}" if hi < 10 ** 6 else f"over {lo - 1}",
                            faulty_engines=n, caught=int(g[f"caught_{key}"].sum()),
                            caught_rate=round(g[f"caught_{key}"].sum() / n, 3) if n else np.nan))
    return pd.DataFrame(out)


def summarise(rows, out, demo_events):
    d = pd.DataFrame(rows)
    d.to_csv(out / "decision_runs.csv", index=False)
    s = (d.groupby(["scenario", "expected"], sort=False)
         .agg(correct=("correct", "mean"), retrain_issued=("retrain_issued", "mean"), retrain_delay=("retrain_delay", "mean"),
              faulty_caught=("faulty_caught", "mean"), alert_precision=("alert_precision", "mean"),
              healthy_alerted=("healthy_alerted", "mean"), recal_delay_flights=("recal_delay_flights", "mean"),
              investigate_delay=("investigate_delay", "mean"), harm_confirmed=("harm_confirmed", "mean"),
              recalibrate_instead=("recalibrate_instead", "mean"),
              recalibrate_named_failed=("recalibrate_named_failed", "mean"),
              runs=("seed", "size")).round(3).reset_index())
    s.to_csv(out / "decision_summary.csv", index=False)
    by_left(d).to_csv(out / "caught_by_flights_left.csv", index=False)
    with open(out / "decisions_seed0.jsonl", "w", encoding="utf-8") as f:
        for sc, ev in demo_events.items():
            for e in ev:
                f.write(json.dumps(dict(scenario=sc, **e)) + "\n")
    rules = dict(K=K, H=H, R=R, share=SHARE, chosen_on="development seeds 10-12",
                 tested_on="seeds 0-4, both halves of the engines", expected=EXPECTED,
                 healthy_alerted="engines without an injected sensor fault that got RECALIBRATE or INSPECT ENGINE; "
                                 "in RETRAIN scenarios counted only until the first RETRAIN, when the monitor is replaced")
    (out / "decision_rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")
    return s