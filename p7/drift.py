import copy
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
ADWIN_GRID = [2e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
DDM_GRID = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]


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
    g = pd.DataFrame(dict(unit=df.unit.to_numpy(), e=np.abs(err), arrive=df.label_step.to_numpy()))
    g = g.groupby("unit").agg(e=("e", "mean"), arrive=("arrive", "first")).reset_index()
    g = g[g.arrive <= steps_max].sort_values(["arrive", "unit"])
    return g.e.to_numpy(), g.arrive.to_numpy()


def make_stream(scenario, seed, pools, model, pipe, sd_fault, sensor=C.FAULT_SENSOR):
    df, t0 = S.build(scenario, pools, seed, sd_fault, sensor)
    df = df.rename(columns={"engine": "unit"})
    order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
    W, sm = pipe.transform(df.iloc[order])
    P = model.predict_df(df.iloc[order]) if hasattr(model, "predict_df") else model.predict(W)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    P, sm = P[inv], sm[inv]
    live = (df.step >= 0).to_numpy()
    P, sm, df = P[live], sm[live], df[live].reset_index(drop=True)
    err = P - np.minimum(df.rul.to_numpy(), C.RUL_CAP)
    steps, arrive = df.step.to_numpy(), df.label_step.to_numpy()
    o = np.lexsort((np.random.default_rng(seed + 7).random(len(df)), arrive))
    o = o[arrive[o] <= steps.max()]
    s = pd.Series(np.abs(err)).groupby(steps).mean()
    return dict(df=df, t0=t0, err=err, sm=sm, steps=steps, step_mean=(s.to_numpy(), s.index.to_numpy()),
                delayed=(err[o], arrive[o]), engine=per_engine(df, err, steps.max()),
                share_after=df.groupby("step").after.mean(), fault_sensor=sensor)


def detect(st, thr, ref, p, twin=None, res_ref=None):
    a = {("DDM", "immediate"): ddm_alarms(st["err"], st["steps"], thr, p["ddm_imm"]),
         ("ADWIN", "immediate"): adwin_alarms(*st["step_mean"], p["adw_imm"]),
         ("DDM", "delayed"): ddm_alarms(*st["delayed"], thr, p["ddm_del"]),
         ("ADWIN", "delayed"): adwin_alarms(np.abs(st["delayed"][0]), st["delayed"][1], p["adw_del"])}
    tr = st.get("psi") or psi_trace(st["sm"], st["steps"], ref)
    st["psi"] = tr
    a[("PSI", "none needed")] = [t for t, v in tr if v > p["psi"]]
    if "thr_eng" in p:
        a[("DDM", "delayed, per engine")] = ddm_alarms(*st["engine"], p["thr_eng"], p["ddm_eng"])
        a[("ADWIN", "delayed, per engine")] = adwin_alarms(*st["engine"], p["adw_eng"])
    if twin is not None:
        tr = st.get("psi_res") or psi_trace(twin.residuals(st["sm"]), st["steps"], res_ref)
        st["psi_res"] = tr
        a[("PSI on residuals", "none needed")] = [t for t, v in tr if v > p["psi_res"]]
    return a


def calibrate(streams, thr, ref, twin=None, res_ref=None):
    p = {}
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
    a = np.array(alarms, dtype=int)
    t0 = st["t0"]
    before, after = a[a < t0], a[a >= t0]
    first = int(after[0]) if len(after) else None
    return dict(alarms_total=int(len(a)), false_alarms=int(len(before)), detected=first is not None, delay=(first - t0) if first is not None else np.nan,
                fleet_share_changed=float(st["share_after"].get(first, np.nan)) if first is not None else np.nan)


FOLDS = (("A", "B"), ("B", "A"))
SWEEP_KINDS = ("sensor_drift", "sensor_stuck", "sensor_spikes")


def cal_pools(half, pools):
    return dict(pools, FD001=half["FD001"])


def run(data_dir, out, model, pipe, val_abs_err, ref, seeds=5, twin=None, res_ref=None, decider=None, sweep_seeds=2):
    from . import decision
    out.mkdir(parents=True, exist_ok=True)
    pools = {fd: S.engine_pool(data_dir, fd, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    halves = S.halves(pools)
    sd_fault = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    sds = S.monitored_sd(pools)
    thr = float(np.quantile(val_abs_err, 0.75))
    p_def = None
    rows, demo, drows, dev, folds, sweep = [], {}, [], {}, {}, []
    for cal_h, eval_h in FOLDS:
        fold = f"calibrate on {cal_h}, test on {eval_h}"
        cal_p, eval_p = cal_pools(halves[cal_h], pools), cal_pools(halves[eval_h], pools)
        cal = [make_stream("none", s, cal_p, model, pipe, sd_fault) for s in CAL_SEEDS]
        p_cal = calibrate(cal, thr, ref, twin, res_ref)
        dec = copy.copy(decider)
        dec.calibrate_R(cal)
        folds[fold] = dict(p_cal, R=dec.R)
        if p_def is None:
            p_def = dict(ddm_imm=DDM_GRID[0], ddm_del=DDM_GRID[0], adw_imm=ADWIN_GRID[0], adw_del=ADWIN_GRID[0],
                         psi=C.PSI_THRESHOLD, ddm_eng=DDM_GRID[0], adw_eng=ADWIN_GRID[0], thr_eng=p_cal["thr_eng"],
                         psi_res=C.PSI_THRESHOLD)
        print(f"  {fold}: PSI limit {p_cal['psi']:.3f}, residual PSI limit {p_cal['psi_res']:.4f}, R {dec.R}")
        for sc in S.SCENARIOS:
            for seed in range(seeds):
                st = make_stream(sc, seed, eval_p, model, pipe, sd_fault)
                st["fold"] = fold
                post = st["df"].after.to_numpy()
                ev = dec.events(st, detect(st, thr, ref, p_cal, twin, res_ref))
                drows.append(decision.score(sc, seed, st, ev))
                for setting, p in (("calibrated", p_cal), ("library default", p_def)):
                    for (det, lab), al in detect(st, thr, ref, p, twin, res_ref).items():
                        rows.append(dict(fold=fold, scenario=sc, seed=seed, setting=setting, detector=det, labels=lab,
                                         t0=st["t0"], mae_before=float(np.mean(np.abs(st["err"][~post]))),
                                         mae_after=float(np.mean(np.abs(st["err"][post]))), **score(al, st)))
                if seed == 0 and cal_h == "A":
                    dev[sc] = ev
                    st["alarms"] = detect(st, thr, ref, p_cal, twin, res_ref)
                    demo[sc] = st
            print(f"    {sc:14s} done")
        if cal_h == "A":
            for sensor in sds.index:
                for kind in SWEEP_KINDS:
                    for seed in range(sweep_seeds):
                        st = make_stream(kind, seed, eval_p, model, pipe, float(sds[sensor]), sensor)
                        st["fold"] = fold
                        ev = dec.events(st, detect(st, thr, ref, p_cal, twin, res_ref))
                        sweep.append(decision.score(kind, seed, st, ev))
            print("    all-sensor sweep done")

    full = [make_stream("none", s, pools, model, pipe, sd_fault) for s in CAL_SEEDS]
    p_full = calibrate(full, thr, ref, twin, res_ref)
    decider.calibrate_R(full)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "drift_runs.csv", index=False)
    summ = (runs.groupby(["setting", "scenario", "detector", "labels"])
            .agg(detected_rate=("detected", "mean"), delay_mean=("delay", "mean"), delay_sd=("delay", "std"),
                 fleet_share_at_detection=("fleet_share_changed", "mean"), false_alarms_mean=("false_alarms", "mean"),
                 alarms_total_mean=("alarms_total", "mean"),
                 mae_before=("mae_before", "mean"), mae_after=("mae_after", "mean"), runs=("seed", "size"))
            .round(3).reset_index())
    summ.to_csv(out / "drift_summary.csv", index=False)
    sw = pd.DataFrame(sweep)
    sw.to_csv(out / "sensor_sweep_runs.csv", index=False)
    sws = (sw.groupby(["fault_sensor", "scenario"])
           .agg(correct=("correct", "mean"), faulty_caught=("faulty_caught", "mean"),
                alert_precision=("alert_precision", "mean"), healthy_alerted=("healthy_alerted", "mean"),
                recal_delay_flights=("recal_delay_flights", "mean"), runs=("seed", "size")).round(3).reset_index())
    sws["symbol"] = sws.fault_sensor.map(C.SYM)
    sws.to_csv(out / "sensor_sweep_summary.csv", index=False)
    (out / "drift_config.json").write_text(json.dumps(dict(
        deployed_model=getattr(model, "name", type(model).__name__), ddm_threshold_source="held-out engines",
        seeds=seeds, calibration_seeds=list(CAL_SEEDS), fleet_size=C.FLEET_SIZE, engines_before=C.N_BEFORE,
        engines_after=C.N_AFTER, ddm_error_threshold_flights=thr,
        split="FD001 test engines split in two halves by engine number; thresholds and R calibrated on one half, "
              "scenarios run on the other, then swapped",
        folds=folds, library_default=p_def, deployed_monitor=dict(p_full, R=decider.R, calibrated_on="all FD001 test engines"),
        psi=dict(bins=C.PSI_BINS, window_rows=C.PSI_WINDOW, every_rows=C.PSI_EVERY, reference="FD001 training data"),
        psi_on_residuals=dict(twin="ridge per sensor, fitted on 80% of FD001 training engines",
                              reference="twin residuals of the other 20% (held out)"),
        fault_onset="random flight, from flight 30 up to 40 flights before the end of the engine's record",
        fault_sensor=f"{C.FAULT_SENSOR} ({C.SYM[C.FAULT_SENSOR]})", fault_sd=sd_fault,
        sensor_sweep=dict(sensors=list(sds.index), kinds=list(SWEEP_KINDS), seeds=sweep_seeds,
                          fold="calibrate on A, test on B")), indent=2), encoding="utf-8")
    _alerts(demo, out / "alerts_seed0.jsonl")
    S.to_messages(demo["none"]["df"].rename(columns={"unit": "engine"}), out / "stream_messages_sample.jsonl")
    _plots(demo, summ, p_full, out)
    dsumm = decision.summarise(drows, out, dev)
    return summ, p_full, dsumm, sws


def _alerts(demo, path):
    with open(path, "w") as f:
        for sc, d in demo.items():
            for (det, lab), al in d["alarms"].items():
                for t in al:
                    f.write(json.dumps(dict(scenario=sc, detector=det, labels=lab, step=t, before_change=bool(t < d["t0"]),
                                            action="notify pipeline: drift suspected, consider retraining")) + "\n")


def _plots(demo, summ, p_cal, out):
    c = C.COLORS
    fa = summ[(summ.scenario == "none")].copy()
    fa["key"] = fa.detector + " (" + fa.labels + ")"
    q = fa.pivot(index="key", columns="setting", values="alarms_total_mean")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    q.plot.barh(ax=ax, color=[c["navy"], c["grey"]])
    ax.set_xscale("symlog")
    ax.set_xlabel("alarms per drift-free stream (all are false), mean over seeds")
    ax.set_ylabel("")
    ax.set_title("Normal wear alone triggers detectors at library defaults")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "false_alarms.png", dpi=160)
    plt.close(fig)