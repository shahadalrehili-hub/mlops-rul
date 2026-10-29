"""Drift detection on the fleet stream: DDM, ADWIN (river) and PSI.

DDM   Gama et al. (2004)        on 'large error' flights (|error| above the 75th percentile on validation)
ADWIN Bifet & Gavalda (2007)    on |error| (fleet mean per time step when labels are immediate)
PSI   population stability index of the 14 smoothed sensors against the training data; needs no labels

Labels: 'immediate' = the true remaining life is known at once (an upper bound);
        'delayed'   = an engine's labels all arrive when it fails, as one unordered batch (realistic).

Two additions that target the cause of false alarms (normal wear), compared with the above:
  PSI on twin residuals   a ridge 'twin' predicts each sensor from the other 13 (fitted on 80% of the FD001
                          training engines; reference = residuals of the other 20%). Wear moves sensors
                          together, so the residual should not drift with engine age; a faulty sensor should.
  per engine (delayed)    when an engine fails its labels arrive together; DDM/ADWIN get ONE value per
                          engine (its mean |error|) instead of hundreds of correlated flight errors.

Calibration: normal wear changes the data even without drift, so each detector's sensitivity is set on
separate drift-free streams (seeds 100-104) to the most sensitive setting with no alarm there.
The scenarios are then run on seeds 0..n-1. Library defaults are also reported for comparison.
Time is in fleet steps (one flight per engine in service).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from river import drift as rdrift
from . import config as C, stream as S

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
CAL_SEEDS = range(100, 105)
ADWIN_GRID = [2e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]       # first = library default
DDM_GRID = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]                 # drift threshold in sd; first = library default


class PSI:
    def __init__(self, ref):
        self.edges = [np.unique(np.quantile(ref[:, j], np.linspace(0, 1, C.PSI_BINS + 1))) for j in range(ref.shape[1])]
        for e in self.edges:
            e[0], e[-1] = -np.inf, np.inf
        self.ref = [self._h(ref[:, j], j) for j in range(ref.shape[1])]

    def _h(self, v, j):
        h, _ = np.histogram(v, bins=self.edges[j])
        return (h + 1e-4) / (h.sum() + 1e-4 * len(h))

    def __call__(self, cur):
        return max(float(np.sum((self._h(cur[:, j], j) - self.ref[j]) * np.log(self._h(cur[:, j], j) / self.ref[j])))
                   for j in range(cur.shape[1]))


def ddm_alarms(err, times, thr, k):
    d, out = rdrift.binary.DDM(drift_threshold=k), []
    for e, t in zip(err, times):
        d.update(bool(abs(e) > thr))
        if d.drift_detected:
            out.append(int(t))
    return out


def adwin_alarms(vals, times, delta):
    d, out = rdrift.ADWIN(delta=delta), []
    for v, t in zip(vals, times):
        d.update(float(v))
        if d.drift_detected:
            out.append(int(t))
    return out


def psi_trace(x, steps, ref):
    det = PSI(ref)
    return [(int(steps[i - 1]), det(x[i - C.PSI_WINDOW:i])) for i in range(C.PSI_WINDOW, len(x) + 1, C.PSI_EVERY)]


def per_engine(df, err, steps_max):
    """One value per engine (mean |error| of its flights), available when the engine fails."""
    g = pd.DataFrame(dict(unit=df.unit.to_numpy(), e=np.abs(err), arrive=df.label_step.to_numpy()))
    g = g.groupby("unit").agg(e=("e", "mean"), arrive=("arrive", "first")).reset_index()
    g = g[g.arrive <= steps_max].sort_values(["arrive", "unit"])
    return g.e.to_numpy(), g.arrive.to_numpy()


def make_stream(scenario, seed, pools, model, pipe, sd_fault):
    df, t0 = S.build(scenario, pools, seed, sd_fault)
    df = df.rename(columns={"engine": "unit"})
    order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
    W, sm = pipe.transform(df.iloc[order])
    # an external model (e.g. FELA-PdM) builds its own inputs from the raw rows
    P = model.predict_df(df.iloc[order]) if hasattr(model, "predict_df") else model.predict(W)
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    P, sm = P[inv], sm[inv]
    live = (df.step >= 0).to_numpy()          # drop history rows from before monitoring started
    P, sm, df = P[live], sm[live], df[live].reset_index(drop=True)
    err = P - np.minimum(df.rul.to_numpy(), C.RUL_CAP)
    steps, arrive = df.step.to_numpy(), df.label_step.to_numpy()
    o = np.lexsort((np.random.default_rng(seed + 7).random(len(df)), arrive))
    o = o[arrive[o] <= steps.max()]
    s = pd.Series(np.abs(err)).groupby(steps).mean()
    return dict(df=df, t0=t0, err=err, sm=sm, steps=steps, step_mean=(s.to_numpy(), s.index.to_numpy()),
                delayed=(err[o], arrive[o]), engine=per_engine(df, err, steps.max()),
                share_after=df.groupby("step").after.mean())


def detect(st, thr, ref, p, twin=None, res_ref=None):
    """All alarm lists for one stream, with parameter set p."""
    a = {("DDM", "immediate"): ddm_alarms(st["err"], st["steps"], thr, p["ddm_imm"]),
         ("ADWIN", "immediate"): adwin_alarms(*st["step_mean"], p["adw_imm"]),
         ("DDM", "delayed"): ddm_alarms(*st["delayed"], thr, p["ddm_del"]),
         ("ADWIN", "delayed"): adwin_alarms(np.abs(st["delayed"][0]), st["delayed"][1], p["adw_del"])}
    tr = st.get("psi") or psi_trace(st["sm"], st["steps"], ref); st["psi"] = tr
    a[("PSI", "none needed")] = [t for t, v in tr if v > p["psi"]]
    if "thr_eng" in p:
        a[("DDM", "delayed, per engine")] = ddm_alarms(*st["engine"], p["thr_eng"], p["ddm_eng"])
        a[("ADWIN", "delayed, per engine")] = adwin_alarms(*st["engine"], p["adw_eng"])
    if twin is not None:
        tr = st.get("psi_res") or psi_trace(twin.residuals(st["sm"]), st["steps"], res_ref); st["psi_res"] = tr
        a[("PSI on residuals", "none needed")] = [t for t, v in tr if v > p["psi_res"]]
    return a


def calibrate(streams, thr, ref, twin=None, res_ref=None):
    """Most sensitive setting with zero alarms on every drift-free calibration stream."""
    p = {}
    # per-engine 'large error' threshold: 75th percentile of engine mean |error| on the drift-free streams
    thr_eng = float(np.quantile(np.concatenate([st["engine"][0] for st in streams]), 0.75))
    for key, grid, fn in (("ddm_eng", DDM_GRID, lambda st, k: ddm_alarms(*st["engine"], thr_eng, k)),
                          ("adw_eng", ADWIN_GRID, lambda st, k: adwin_alarms(*st["engine"], k)),
                          ("ddm_imm", DDM_GRID, lambda st, k: ddm_alarms(st["err"], st["steps"], thr, k)),
                          ("ddm_del", DDM_GRID, lambda st, k: ddm_alarms(*st["delayed"], thr, k)),
                          ("adw_imm", ADWIN_GRID, lambda st, k: adwin_alarms(*st["step_mean"], k)),
                          ("adw_del", ADWIN_GRID, lambda st, k: adwin_alarms(np.abs(st["delayed"][0]), st["delayed"][1], k))):
        ok = next((k for k in grid if all(len(fn(st, k)) == 0 for st in streams)), None)
        p[key] = ok if ok is not None else grid[-1]
        p[key + "_zero_alarms_reached"] = ok is not None
    vals = [v for st in streams for _, v in (st.get("psi") or psi_trace(st["sm"], st["steps"], ref))]
    p["psi"] = float(max(vals) * 1.1)
    p["thr_eng"] = thr_eng
    if twin is not None:
        vals = []
        for st in streams:
            st["psi_res"] = st.get("psi_res") or psi_trace(twin.residuals(st["sm"]), st["steps"], res_ref)
            vals += [v for _, v in st["psi_res"]]
        p["psi_res"] = float(max(vals) * 1.1)
    return p


def score(alarms, st):
    a = np.array(alarms, dtype=int); t0 = st["t0"]
    before, after = a[a < t0], a[a >= t0]
    first = int(after[0]) if len(after) else None
    return dict(alarms_total=int(len(a)), false_alarms=int(len(before)), detected=first is not None, delay=(first - t0) if first is not None else np.nan,
                fleet_share_changed=float(st["share_after"].get(first, np.nan)) if first is not None else np.nan)


def run(data_dir, out, model, pipe, val_abs_err, ref, seeds=5, twin=None, res_ref=None, decider=None):
    out.mkdir(parents=True, exist_ok=True)
    pools = {fd: S.engine_pool(data_dir, fd, fd) for fd in ("FD001", "FD002", "FD003")}
    sd_fault = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    cal = [make_stream("none", s, pools, model, pipe, sd_fault) for s in CAL_SEEDS]
    # DDM 'large error' threshold: 75th percentile of |error| on validation engines; a pre-trained model
    # has no validation engines of ours, so the drift-free calibration streams are used instead
    thr_src = "validation engines" if val_abs_err is not None else "drift-free calibration streams"
    thr = float(np.quantile(val_abs_err if val_abs_err is not None else np.abs(np.concatenate([c["err"] for c in cal])), 0.75))
    p_cal = calibrate(cal, thr, ref, twin, res_ref)
    p_def = dict(ddm_imm=DDM_GRID[0], ddm_del=DDM_GRID[0], adw_imm=ADWIN_GRID[0], adw_del=ADWIN_GRID[0], psi=C.PSI_THRESHOLD,
                 ddm_eng=DDM_GRID[0], adw_eng=ADWIN_GRID[0], thr_eng=p_cal["thr_eng"], psi_res=C.PSI_THRESHOLD)
    print(f"  calibrated on drift-free streams: {p_cal}")
    rows, demo, drows, dev = [], {}, [], {}
    for sc in S.SCENARIOS:
        for seed in range(seeds):
            st = make_stream(sc, seed, pools, model, pipe, sd_fault)
            post = st["df"].after.to_numpy()
            if decider is not None:
                from . import decision
                ev = decider.events(st, detect(st, thr, ref, p_cal, twin, res_ref))
                drows.append(decision.score(sc, seed, st, ev))
                if seed == 0:
                    dev[sc] = ev
            for setting, p in (("calibrated", p_cal), ("library default", p_def)):
                for (det, lab), al in detect(st, thr, ref, p, twin, res_ref).items():
                    rows.append(dict(scenario=sc, seed=seed, setting=setting, detector=det, labels=lab, t0=st["t0"],
                                     mae_before=float(np.mean(np.abs(st["err"][~post]))),
                                     mae_after=float(np.mean(np.abs(st["err"][post]))), **score(al, st)))
            if seed == 0:
                st["alarms"] = detect(st, thr, ref, p_cal, twin, res_ref); demo[sc] = st
        print(f"  {sc:14s} done")
    runs = pd.DataFrame(rows); runs.to_csv(out / "drift_runs.csv", index=False)
    summ = (runs.groupby(["setting", "scenario", "detector", "labels"])
            .agg(detected_rate=("detected", "mean"), delay_mean=("delay", "mean"), delay_sd=("delay", "std"),
                 fleet_share_at_detection=("fleet_share_changed", "mean"), false_alarms_mean=("false_alarms", "mean"),
                 alarms_total_mean=("alarms_total", "mean"),
                 mae_before=("mae_before", "mean"), mae_after=("mae_after", "mean"))
            .round(3).reset_index())
    summ.to_csv(out / "drift_summary.csv", index=False)
    (out / "drift_config.json").write_text(json.dumps(dict(
        deployed_model=getattr(model, "name", type(model).__name__), ddm_threshold_source=thr_src,
        seeds=seeds, calibration_seeds=list(CAL_SEEDS), fleet_size=C.FLEET_SIZE, engines_before=C.N_BEFORE,
        engines_after=C.N_AFTER, ddm_error_threshold_flights=thr, calibrated=p_cal, library_default=p_def,
        psi=dict(bins=C.PSI_BINS, window_rows=C.PSI_WINDOW, every_rows=C.PSI_EVERY, reference="FD001 training data"),
        psi_on_residuals=dict(twin="ridge per sensor, fitted on 80% of FD001 training engines",
                              reference="twin residuals of the other 20% (held out)"),
        fault_sensor=f"{C.FAULT_SENSOR} ({C.SYM[C.FAULT_SENSOR]})", fault_sd=sd_fault), indent=2), encoding="utf-8")
    _alerts(demo, out / "alerts_seed0.jsonl")
    S.to_messages(demo["none"]["df"].rename(columns={"unit": "engine"}), out / "stream_messages_sample.jsonl")
    _plots(demo, summ, p_cal, out)
    dsumm = None
    if decider is not None:
        from . import decision
        dsumm = decision.summarise(drows, out, dev)
    return summ, p_cal, dsumm


def _alerts(demo, path):
    with open(path, "w") as f:
        for sc, d in demo.items():
            for (det, lab), al in d["alarms"].items():
                for t in al:
                    f.write(json.dumps(dict(scenario=sc, detector=det, labels=lab, step=t, before_change=bool(t < d["t0"]),
                                            action="notify pipeline: drift suspected, consider retraining")) + "\n")


def _plots(demo, summ, p_cal, out):
    c = C.COLORS; dc = {"DDM": c["purple"], "ADWIN": c["green"], "PSI": c["orange"], "PSI on residuals": c["blue"]}
    for sc, d in demo.items():
        df, err, t0 = d["df"], d["err"], d["t0"]
        m = pd.Series(np.abs(err)).groupby(df.step.to_numpy()).mean().rolling(10, min_periods=1).mean()
        res = "psi_res" in d
        fig, ax = plt.subplots(4 if res else 3, 1, figsize=(11, 8.6 if res else 7), sharex=True,
                               gridspec_kw={"height_ratios": [2, 1, 1, 1] if res else [2, 1, 1]})
        ax[0].plot(m.index, m.values, color=c["navy"], lw=1.4, label="|error|, fleet mean per step (10-step avg)")
        ax[0].set_ylabel("RUL error (flights)"); ax[0].set_title(f"Scenario: {sc} (calibrated detectors, seed 0)")
        ax[1].plot(d["share_after"].index, d["share_after"].values, color=c["grey"], lw=1.4)
        ax[1].set_ylabel("fleet share\nafter change")
        t, v = zip(*d["psi"]); ax[2].plot(t, v, color=dc["PSI"], lw=1.4)
        ax[2].axhline(p_cal["psi"], color=c["grey"], ls=":", lw=1); ax[2].set_ylabel("max PSI")
        if res:
            t, v = zip(*d["psi_res"]); ax[3].plot(t, v, color=dc["PSI on residuals"], lw=1.4)
            ax[3].axhline(p_cal["psi_res"], color=c["grey"], ls=":", lw=1); ax[3].set_ylabel("max PSI\n(twin residuals)")
        ax[-1].set_xlabel("fleet time step (one flight per engine in service)")
        for a in ax:
            a.axvline(t0, color=c["red"], ls="--", lw=1.4)
        y = max(m.values) * 1.05
        for i, ((det, lab), al) in enumerate(d["alarms"].items()):
            if al:
                ax[0].scatter(al, np.full(len(al), y * (1 - 0.06 * i)), marker="v", s=30, color=dc[det],
                              alpha=.45 if lab.startswith("delayed") else .95,
                              edgecolors="k" if "per engine" in lab else "none", linewidths=.6, label=f"{det} ({lab})")
        ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
        fig.tight_layout(); fig.savefig(out / f"timeline_{sc}.png", dpi=150); plt.close(fig)

    s = summ[(summ.setting == "calibrated") & (summ.scenario != "none")].copy()
    s["key"] = s.detector + " (" + s.labels + ")"
    p = s.pivot(index="scenario", columns="key", values="delay_mean")
    cmap = {"ADWIN (immediate)": c["green"], "ADWIN (delayed)": "#9CC7AE", "ADWIN (delayed, per engine)": "#5E9C76",
            "DDM (immediate)": c["purple"], "DDM (delayed)": "#B9A9D6", "DDM (delayed, per engine)": "#8E79BF",
            "PSI (none needed)": c["orange"], "PSI on residuals (none needed)": c["blue"]}
    fig, ax = plt.subplots(figsize=(12, 4.6)); p.plot.bar(ax=ax, width=.85, color=[cmap.get(k, c["grey"]) for k in p.columns])
    ax.set_ylabel("mean detection delay (steps)"); ax.set_xlabel("")
    ax.set_title("Calibrated detectors: delay after the change (lower is better; no bar = never detected)")
    plt.xticks(rotation=0); ax.legend(frameon=False, fontsize=8, ncol=3); fig.tight_layout()
    fig.savefig(out / "detection_delay.png", dpi=160); plt.close(fig)

    fa = summ[(summ.scenario == "none")].copy(); fa["key"] = fa.detector + " (" + fa.labels + ")"
    q = fa.pivot(index="key", columns="setting", values="alarms_total_mean")
    fig, ax = plt.subplots(figsize=(9, 4.6)); q.plot.barh(ax=ax, color=[c["navy"], c["grey"]]); ax.set_xscale("symlog")
    ax.set_xlabel("alarms per drift-free stream (all are false), mean over seeds")
    ax.set_ylabel(""); ax.set_title("Normal wear alone triggers detectors at library defaults")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out / "false_alarms.png", dpi=160); plt.close(fig)
