import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")
from p7 import data as D, models as M
from p7 import story, modeling, ablation, retrain, drift, attribution, sensor_health, decision, closed_loop, monitor_store, figures


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw", help="folder with train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model-seeds", type=int, default=3)
    ap.add_argument("--drift-seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--figures", action="store_true", help="only redraw the figures from an earlier run")
    a = ap.parse_args()
    if a.quick:
        a.model_seeds, a.drift_seeds = 1, 1
    return a


def check_data(folder):
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        for n in ("train", "test", "RUL"):
            if not (Path(folder) / f"{n}_{fd}.txt").exists():
                raise SystemExit(f"missing {n}_{fd}.txt in {folder}")


def redraw(out):
    figures.run(out / "07_figures", pd.read_csv(out / "02_models" / "retrain.csv"),
                pd.read_csv(out / "03_drift" / "decision_summary.csv"), pd.read_csv(out / "03_drift" / "drift_summary.csv"))
    print(f"figures -> {out / '07_figures'}")


def main():
    a = parse_args()
    out = Path(a.out)
    if a.figures:
        return redraw(out)
    check_data(a.data)
    out.mkdir(exist_ok=True)
    t = time.time()

    print("1/6 preprocessing story")
    story.run(a.data, out / "01_preprocessing")

    print("2/6 models")
    model, mpipe, chosen, msum, _, dep = modeling.run(a.data, out / "02_models", a.model_seeds)
    print("  smoothing sensitivity (base model)")
    ablation.run(a.data, out / "02_models", a.model_seeds)
    print("  cycle number as an extra feature")
    cyc = ablation.cycle_run(a.data, out / "02_models", chosen, a.model_seeds)
    rtr = None
    if dep["cv"] is not None:
        print("  retraining check (deployed recipe on FD001 + new data)")
        rtr = retrain.run(a.data, out / "02_models", dep["test"], chosen)

    train, test, rul = D.load(a.data, "FD001")
    train, test = D.add_rul(train, test, rul)
    if dep["cv"] is not None:
        vae = dep["oof_abs_err"]
    else:
        X, y, g = D.training_set(mpipe, train)
        vae = np.abs(model.predict(X[model.val_idx]) - y[model.val_idx])
    model = M.OnPipeline(model, mpipe, chosen)
    pipe = D.Pipeline(train)

    sm = pipe.transform(train)[1]
    tr, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(train, groups=train.unit))
    twin = attribution.Twin(sm[tr])
    res_ref = twin.residuals(sm[ho])

    print("3/6 sensor-health monitor")
    shs, shr, shp, robust = sensor_health.run(a.data, out / "05_sensor_health", pipe)
    decider = decision.Decider(robust, shr["limits"]["robust"], pipe.sensors)

    print(f"4/6 fleet stream, drift detection and decisions (deployed model: {chosen})")
    dsum, p_cal, decs, sweep = drift.run(a.data, out / "03_drift", model, pipe, vae, sm, a.drift_seeds, twin, res_ref,
                                         decider)
    monitor_store.save(out / "02_models" / "models" / "monitor_v1", pipe, twin, res_ref, sm, p_cal,
                       float(np.quantile(vae, 0.75)), decider, "FD001 train")

    loop = None
    if dep["cv"] is not None:
        print("5/6 after RETRAIN: model and monitor refitted, mixed fleet")
        loop = closed_loop.run(a.data, out / "06_closed_loop", model, vae, chosen, range(a.drift_seeds))

    print("6/6 attribution pilot")
    attribution.run(a.data, out / "04_attribution", pipe)

    figures.run(out / "07_figures", rtr, decs, dsum)
    summary(out, msum, chosen, dsum, a, time.time() - t, decs, dep, rtr, loop, sweep, cyc)
    print(f"done in {(time.time() - t) / 60:.1f} min -> {out / 'SUMMARY.md'}")


NAMES = {"none": "No change", "conditions": "New conditions", "fault_mode": "New fault mode",
         "conditions_fault": "Both", "sensor_drift": "Sensor drift", "sensor_stuck": "Sensor stuck",
         "sensor_spikes": "Sensor spikes", "sensor_multi": "4-5 sensors fail (5 engines)"}
NEW_DATA = {"conditions": "FD002", "fault_mode": "FD003", "conditions_fault": "FD004"}


def fmt(v, d=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{v:.{d}f}"


def pct(v):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0%}"


def models_part(msum, dep, cyc):
    order = [c.name for c in modeling.CANDIDATES if c.name in msum.index]
    rows = [("Validation RMSE", "val_rmse_mean", 2), ("RMSE", "FD001_rmse_mean", 2), ("MAE", "FD001_mae_mean", 2),
            ("R²", "FD001_r2_mean", 3), ("NASA score", "FD001_nasa_mean", 0)]
    L = ["## 1. Models (FD001 test, mean of the model seeds)", "",
         "| | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for name, col, d in rows:
        L.append(f"| {name} | " + " | ".join(fmt(msum.loc[m, col], d) for m in order) + " |")
    if dep is not None and dep["cv"] is not None:
        cv, r = dep["cv"], dep["test"]["FD001"]
        L += ["", f"Deployed: 5-fold CV {cv['cv_rmse_mean']:.2f} ± {cv['cv_rmse_sd']:.2f}, {cv['n_trees']} trees, "
                  f"FD001 test RMSE {r['rmse']:.2f}, R² {r['r2']:.3f}."]
    if cyc is not None:
        c = cyc.set_index("features")
        L += ["", "Cycle number as a feature (same model type, same seeds; the deployed model uses it):", "",
              "| Features | Validation RMSE | Test RMSE | Test R² |", "|---|---|---|---|"]
        for f in c.index:
            L.append(f"| {f} | {c.loc[f, 'val_mean']:.2f} ± {c.loc[f, 'val_sd']:.2f} | "
                     f"{c.loc[f, 'test_mean']:.2f} ± {c.loc[f, 'test_sd']:.2f} | {c.loc[f, 'r2_mean']:.3f} |")
    return L + [""]


def retrain_part(dep, rtr):
    if rtr is None:
        return []
    L = ["## 2. New data: before and after RETRAIN (test files)", "",
         "| Test data | RMSE before | RMSE after | R² before | R² after |", "|---|---|---|---|---|"]
    for _, r in rtr.iterrows():
        fd = NEW_DATA[r.scenario]
        L.append(f"| {fd} ({NAMES[r.scenario].lower()}) | {r[fd + '_before']:.2f} | {r[fd + '_after']:.2f} | "
                 f"{r[fd + '_r2_before']:.3f} | {r[fd + '_r2_after']:.3f} |")
    lo, hi = rtr.FD001_r2_after.min(), rtr.FD001_r2_after.max()
    L += ["", f"FD001 after RETRAIN: R² {lo:.3f}-{hi:.3f} (was {dep['test']['FD001']['r2']:.3f}).",
          "Retraining uses the full training set of the new subset, i.e. engines that have already failed. "
          "In service these labels arrive only after RETRAIN is issued."]
    return L + [""]


def decision_part(decs, dsum, out):
    if decs is None:
        return []
    right = int(round((decs.correct * decs.runs).sum()))
    L = [f"## 3. Decisions: fleet decision right in {right} of {int(decs.runs.sum())} runs", "",
         "Calibrated on one half of the FD001 test engines and tested on the other half, then swapped. "
         "Sensor faults start at a random flight after a healthy period.", "",
         "| Scenario | Right action | Fleet decision right | Speed | Faulty engines caught | Alerts that were right | Healthy engines alerted |",
         "|---|---|---|---|---|---|---|"]
    for _, r in decs.iterrows():
        if r.expected == "RETRAIN":
            speed = f"{fmt(r.retrain_delay, 0)} steps"
        elif r.expected == "RECALIBRATE":
            speed = f"{fmt(r.recal_delay_flights, 0)} flights after onset"
        else:
            speed = "-"
        L.append(f"| {NAMES.get(r.scenario, r.scenario)} | {r.expected} | {r.correct:.0%} | {speed} | "
                 f"{pct(r.faulty_caught)} | {pct(r.alert_precision)} | {pct(r.healthy_alerted)} |")
    m = decs[decs.scenario == "sensor_multi"]
    if len(m) and not np.isnan(m.recalibrate_instead.iloc[0]):
        r = m.iloc[0]
        L += ["", f"4-5 sensors fail: only INSPECT ENGINE counts as right. {pct(r.recalibrate_instead)} of the faulty "
                  f"engines got RECALIBRATE instead; {pct(r.recalibrate_named_failed)} of those RECALIBRATE alerts named "
                  "a sensor that had failed."]
    L += ["", "Healthy engines alerted: engines without an injected sensor fault that received RECALIBRATE or "
              "INSPECT ENGINE; in the RETRAIN scenarios only until RETRAIN, when the monitor is replaced. "
              "The CUSUM limit is set so that about 5% of healthy engines raise a flag over their life.", ""]
    left = out / "03_drift" / "caught_by_flights_left.csv"
    if left.exists():
        b = pd.read_csv(left)
        cols = list(dict.fromkeys(b.flights_after_onset))
        L += ["Faulty engines caught, by flights left between fault onset and the end of the engine's record:", "",
              "| Fault | " + " | ".join(f"{c} flights" for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for sc, g in b.groupby("scenario", sort=False):
            g = g.set_index("flights_after_onset")
            L.append(f"| {NAMES[sc]} | " + " | ".join(
                f"{pct(g.loc[c, 'caught_rate'])} ({g.loc[c, 'caught']} of {g.loc[c, 'faulty_engines']})" for c in cols) + " |")
        L.append("")
    psi = dsum[dsum.detector.isin(["PSI", "PSI on residuals"])]
    cal = psi[psi.setting == "calibrated"].set_index(["scenario", "detector"])
    dft = psi[(psi.setting == "library default") & (psi.scenario == "none")].set_index("detector")
    L += ["Standard PSI against PSI on twin residuals, both calibrated to zero alarms on change-free streams:", "",
          "| Scenario | PSI: steps to alarm | PSI on residuals: steps to alarm |", "|---|---|---|"]
    for sc in ("conditions", "fault_mode", "conditions_fault", "sensor_drift", "sensor_stuck", "sensor_spikes"):
        cell = []
        for det in ("PSI", "PSI on residuals"):
            r = cal.loc[(sc, det)]
            cell.append(f"{r.delay_mean:.0f} ({r.detected_rate:.0%} of runs)" if r.detected_rate > 0 else "never")
        L.append(f"| {NAMES[sc]} | {cell[0]} | {cell[1]} |")
    L += ["", f"Change-free streams, library default limit 0.25: standard PSI {dft.loc['PSI', 'alarms_total_mean']:.1f} "
              f"false alarms per run, PSI on residuals {dft.loc['PSI on residuals', 'alarms_total_mean']:.1f}.", ""]
    return L


def sweep_part(sw):
    if sw is None or not len(sw):
        return []
    g = sw.groupby("scenario", sort=False).agg(correct=("correct", "mean"), caught=("faulty_caught", "mean"),
                                               worst=("faulty_caught", "min"), healthy=("healthy_alerted", "mean"))
    worst = sw.loc[sw.groupby("scenario").faulty_caught.idxmin()].set_index("scenario")
    L = [f"## 4. Sensor faults on each of the {sw.fault_sensor.nunique()} monitored sensors", "",
         "| Fault | Fleet decision right | Faulty engines caught (mean) | Weakest sensor | Healthy engines alerted |",
         "|---|---|---|---|---|"]
    for sc, r in g.iterrows():
        w = worst.loc[sc]
        L.append(f"| {NAMES[sc]} | {r.correct:.0%} | {r.caught:.0%} | {w.symbol} ({pct(w.faulty_caught)}) | {pct(r.healthy)} |")
    return L + ["", "Per-sensor results: results/03_drift/sensor_sweep_summary.csv", ""]


def loop_part(loop):
    if loop is None:
        return []
    summ, err, _ = loop
    right = lambda d: int(round((d.correct * d.runs).sum()))
    total = lambda d: int(d.runs.sum())
    ok = summ[summ.setup == "monitor refitted"]
    L = [f"## 5. After RETRAIN, mixed fleet: fleet decision right in {right(ok)} of {total(ok)} runs", "",
         "| New data | No change | Sensor faults | Healthy engines alerted (no change) | Faulty engines caught | Stream RMSE before -> after |",
         "|---|---|---|---|---|---|"]
    for w, fd in NEW_DATA.items():
        d = ok[ok.world == w]
        n, f = d[d.scenario == "none"], d[d.scenario != "none"]
        e = err[(err.world == w) & (err.engines == fd)].iloc[0]
        L.append(f"| {fd} | {right(n)} of {total(n)} | {right(f)} of {total(f)} | {pct(n.healthy_alerted.mean())} | "
                 f"{pct((f.faulty_caught * f.runs).sum() / f.runs.sum())} | {e.before_retrain:.2f} -> {e.after_retrain:.2f} |")
    L += ["", "Which part of the refit matters:", "", "| Setup | Fleet decision right | Healthy engines alerted (no change) |",
          "|---|---|---|"]
    for setup in summ.setup.unique():
        d = summ[summ.setup == setup]
        L.append(f"| {setup} | {right(d)} of {total(d)} | {pct(d[d.scenario == 'none'].healthy_alerted.mean())} |")
    return L + [""]


def summary(out, msum, chosen, dsum, a, secs, decs=None, dep=None, rtr=None, loop=None, sweep=None, cyc=None):
    L = ["# Project 7 - results summary", "",
         f"Deployed model: **{chosen}**. Model seeds {a.model_seeds}, stream seeds {a.drift_seeds} on each half of the engines. "
         f"Run time {secs / 60:.1f} min.", ""]
    L += models_part(msum, dep, cyc)
    L += retrain_part(dep, rtr)
    L += decision_part(decs, dsum, out)
    L += sweep_part(sweep)
    L += loop_part(loop)
    (out / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()