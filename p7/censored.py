"""Feasibility test: can right-censored labels detect concept drift before engines fail?

Idea. An engine that is still flying at flight c_t tells us, for every earlier flight c_s, that its true
remaining life was at least c_t - c_s. So a prediction p_s below min(c_t - c_s, RUL_CAP) is certainly wrong,
by at least that gap, and we know it BEFORE the engine fails. Delayed labels (DDM per engine) only arrive at
failure.

Detector (fixed before looking at results)
  per engine e at step t:  c_e(t) = max over its live flights s <= t of  min(c_t - c_s, RUL_CAP) - p_s   (>= 0)
  fleet signal S(t)       = mean of c_e(t) over engines in service at t
  alarm when S(t) > threshold; threshold = 1.1 x the largest S on drift-free calibration streams (seeds
  100-104), the same rule as PSI.  Scored on test seeds 0-4.

New scenarios: pure concept drift, the sensor relations are unchanged, only how long engines live
  life_longer   after the change, engines degrade 1.5x slower and live 1.5x longer
  life_shorter  0.7x (live shorter)
  life_same     same transformation with factor 1.0: a control, it must raise nothing
How: per test engine and sensor, trend = quadratic fit over flights, noise = residuals. The stretched engine
reads trend(i / k) plus residual ROWS resampled from the same engine (all sensors share the row, so the
noise level and the cross-sensor noise are kept). Its remaining life at the end of the record is k x the
original. Limits: synthetic; slower degradation is one possible kind of pure concept drift.

    python -m p7.censored --data PATH/TO/data/raw --results results
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from . import config as C, data as D, stream as S, drift, attribution, sensor_health as SH, decision

NEW = {"life_same": 1.0, "life_longer": 1.5, "life_shorter": 0.7}
SCEN = S.SCENARIOS + list(NEW)
_BUILD = S.build                      # the original builder


def stretch(engine, k, rng):
    r = engine["rows"]; n = len(r); t = np.arange(n, dtype=float)
    cols = C.SETTINGS + C.SENSORS
    X = r[cols].to_numpy(dtype=float)
    coef = [np.polyfit(t, X[:, j], 2) for j in range(X.shape[1])]
    trend = np.column_stack([np.polyval(c, t) for c in coef]); resid = X - trend
    n2 = int(np.floor(k * (n - 1))) + 1; t2 = np.arange(n2) / k
    new = np.column_stack([np.polyval(c, t2) for c in coef]) + resid[rng.integers(0, n, n2)]
    out = pd.DataFrame(new, columns=cols)
    rul_last = int(round(k * engine["rul_last"]))
    out.insert(0, "cycle", np.arange(1, n2 + 1)); out.insert(0, "unit", engine["unit"])
    out["RUL"] = rul_last + (n2 - 1 - np.arange(n2)); out["RUL_capped"] = out.RUL.clip(upper=C.RUL_CAP)
    return dict(engine, rows=out, rul_last=rul_last, fault=None)


def build(scenario, pools, seed, sd_fault):
    if scenario not in NEW:
        return _BUILD(scenario, pools, seed, sd_fault)
    rng = np.random.default_rng(seed)                                  # same draws as S.build for the pools
    a = [pools["FD001"][i] for i in rng.permutation(len(pools["FD001"]))][:C.N_BEFORE]
    b = [pools["FD001"][i] for i in rng.permutation(len(pools["FD001"]))][:C.N_AFTER]
    b = [stretch(e, NEW[scenario], rng) for e in b]
    return S._simulate([(e, False) for e in a] + [(e, True) for e in b], rng)


def make_stream(scenario, seed, pools, model, pipe, sd_fault):
    S.build = build
    try:
        return drift.make_stream(scenario, seed, pools, model, pipe, sd_fault)
    finally:
        S.build = _BUILD


def censored_signal(st, pred):
    """S(t) for every step; uses only predictions and the fact that an engine is still sending."""
    df = st["df"]; steps = df.step.to_numpy(); units = df.unit.to_numpy(); cyc = df.cycle.to_numpy()
    T = steps.max() + 1; tot = np.zeros(T); cnt = np.zeros(T)
    for u in np.unique(units):
        idx = np.where(units == u)[0]; idx = idx[np.argsort(steps[idx])]
        c, p, s = cyc[idx], pred[idx], steps[idx]
        gap = np.minimum(c[:, None] - c[None, :], C.RUL_CAP)            # rows: now t, cols: earlier flight s
        v = np.where(np.tril(np.ones_like(gap, dtype=bool)), gap - p[None, :], 0).max(1)
        tot[s] += np.maximum(v, 0); cnt[s] += 1
    # v2: the fleet signal is read only while the fleet is full (FLEET_SIZE engines); when the queue runs out
    # at the end of a stream only a few engines remain and their mean is not a fleet-level quantity
    return np.where(cnt == C.FLEET_SIZE, tot / np.maximum(cnt, 1), np.nan)


def first_after(alarms, t0):
    a = [x for x in alarms if x >= t0]
    return (a[0] - t0) if a else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/06_censored"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=20)   # v2 tested on fresh seeds 20-24 (v1 used 0-4)
    a = ap.parse_args(); R = Path(a.results); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import joblib, lightgbm as lgb

    class ModelV1:
        def __init__(self, f):
            self.b = lgb.Booster(model_file=str(f / "lightgbm_FD001_seed0.txt")); self.pipe = joblib.load(f / "pipeline_FD001.joblib")
            self.name = "LightGBM v1"
        def predict_df(self, df):
            return np.clip(self.b.predict(D.window_features(self.pipe.transform(df)[0])), 0, None)

    model = ModelV1(R / "02_models" / "models")
    cfg = json.loads((R / "03_drift" / "drift_config.json").read_text()); p = cfg["calibrated"]; thr = cfg["ddm_error_threshold_flights"]
    lim = json.loads((R / "05_sensor_health" / "sensor_health.json").read_text())["limits"]["robust"]
    train, test, rul = D.load(a.data, "FD001"); train, test = D.add_rul(train, test, rul)
    mon = D.Pipeline(train); sm = mon.transform(train)[1]
    from sklearn.model_selection import GroupShuffleSplit
    tr, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(train, groups=train.unit))
    twin = attribution.Twin(sm[tr]); res_ref = twin.residuals(sm[ho])
    decider = decision.Decider(SH.Robust(sm), lim, mon.sensors)
    pools = {fd: S.engine_pool(a.data, fd, fd) for fd in ("FD001", "FD002", "FD003")}
    sd_fault = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())

    def signal(st):
        return censored_signal(st, st["err"] + np.minimum(st["df"].rul.to_numpy(), C.RUL_CAP))  # prediction = err + capped truth

    cal = [signal(make_stream("none", s, pools, model, mon, sd_fault)) for s in drift.CAL_SEEDS]
    cthr = float(max(np.nanmax(c) for c in cal) * 1.1)
    print(f"censored-signal threshold (drift-free seeds 100-104): {cthr:.2f} flights")
    rows, traces = [], {}
    for sc in SCEN:
        for seed in range(a.seed_start, a.seed_start + a.seeds):
            st = make_stream(sc, seed, pools, model, mon, sd_fault); t0 = st["t0"]
            sig = signal(st); cal_alarms = list(np.where(np.nan_to_num(sig, nan=-1) > cthr)[0])
            al = drift.detect(st, thr, sm, p, twin, res_ref)
            ev = decider.events(st, al)
            post = st["df"].after.to_numpy()
            rt = [e["step"] for e in ev if e["action"] == "RETRAIN"]
            rows.append(dict(scenario=sc, seed=seed, t0=t0,
                             mae_before=float(np.mean(np.abs(st["err"][~post]))), mae_after=float(np.mean(np.abs(st["err"][post]))),
                             bias_after=float(np.mean(st["err"][post])),
                             censored_false=int(sum(x < t0 for x in cal_alarms)), censored_delay=first_after(cal_alarms, t0),
                             ddm_eng_false=int(sum(x < t0 for x in al[("DDM", "delayed, per engine")])),
                             ddm_eng_delay=first_after(al[("DDM", "delayed, per engine")], t0),
                             psi_res_delay=first_after(al[("PSI on residuals", "none needed")], t0),
                             retrain_delay=first_after(rt, t0), retrain_before=any(x < t0 for x in rt)))
            if seed == a.seed_start:
                traces[sc] = (sig, t0)
            print(f"  {sc:14s} seed {seed}: censored {rows[-1]['censored_delay']}, DDM/engine {rows[-1]['ddm_eng_delay']}, "
                  f"MAE {rows[-1]['mae_before']:.1f}->{rows[-1]['mae_after']:.1f}, bias after {rows[-1]['bias_after']:+.1f}")
    r = pd.DataFrame(rows); r.to_csv(out / "censored_runs.csv", index=False)
    det = lambda c: (c.notna().mean())
    s = r.groupby("scenario", sort=False).agg(
        mae_before=("mae_before", "mean"), mae_after=("mae_after", "mean"), bias_after=("bias_after", "mean"),
        censored_detected=("censored_delay", det), censored_delay=("censored_delay", "mean"), censored_false=("censored_false", "mean"),
        ddm_eng_detected=("ddm_eng_delay", det), ddm_eng_delay=("ddm_eng_delay", "mean"), ddm_eng_false=("ddm_eng_false", "mean"),
        psi_res_detected=("psi_res_delay", det), psi_res_delay=("psi_res_delay", "mean"),
        retrain_issued=("retrain_delay", det), retrain_delay=("retrain_delay", "mean"), runs=("seed", "size")).round(2).reset_index()
    s.to_csv(out / "censored_summary.csv", index=False)
    (out / "censored_config.json").write_text(json.dumps(dict(threshold_flights=cthr, calibration_seeds=list(drift.CAL_SEEDS),
                                                              test_seeds=list(range(a.seed_start, a.seed_start + a.seeds)), version="v2: full-fleet steps only", factors=NEW, rul_cap=C.RUL_CAP), indent=2))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 3, figsize=(13, 8), sharey=True)
    for ax, sc in zip(axs.flat, SCEN):
        sig, t0 = traces[sc]; ax.plot(sig, color=C.COLORS["navy"], lw=1); ax.axvline(t0, color=C.COLORS["grey"], ls="--")
        ax.axhline(cthr, color=C.COLORS["orange"], lw=1); ax.set_title(sc, fontsize=10)
    fig.suptitle(f"Censored signal S(t): certain under-prediction, mean over a full fleet (seed {a.seed_start})")
    fig.supxlabel("fleet step"); fig.supylabel("flights"); fig.tight_layout(); fig.savefig(out / "censored_signal.png", dpi=150)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
