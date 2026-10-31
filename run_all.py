"""Project 7 (my part): data preprocessing, base model, simulated fleet stream, drift detection, attribution pilot,
sensor-health monitor.

    python run_all.py --data data/raw                 # full run (about 10-20 min on a desktop CPU)
    python run_all.py --data data/raw --quick         # 1 seed each, to check the setup (about 3 min)

Writes everything to results/ and a summary in results/SUMMARY.md.
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")
from p7 import config as C, data as D, models as M, story, modeling, drift, attribution, sensor_health, decision, ablation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw", help="folder with train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model-seeds", type=int, default=3)
    ap.add_argument("--drift-seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--deployed", choices=["chosen", "fela"], default="chosen",
                    help="model the monitor watches: our chosen model, or the pre-trained FELA-PdM")
    ap.add_argument("--fela", default="external/fela_pdm", help="folder with FELA-PdM modeling.py, config.json, cmapss_FD001.safetensors")
    a = ap.parse_args()
    if a.quick:
        a.model_seeds, a.drift_seeds = 1, 1
    out = Path(a.out); out.mkdir(exist_ok=True); t = time.time()
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        for n in ("train", "test", "RUL"):
            if not (Path(a.data) / f"{n}_{fd}.txt").exists():
                raise SystemExit(f"missing {n}_{fd}.txt in {a.data}")

    print("1/5 preprocessing story"); s = story.run(a.data, out / "01_preprocessing")
    print("2/5 models"); model, mpipe, chosen, msum, phase, dep = modeling.run(a.data, out / "02_models", a.model_seeds)
    print("  smoothing sensitivity (base model)"); asum, ares = ablation.run(a.data, out / "02_models", a.model_seeds)
    train, test, rul = D.load(a.data, "FD001"); train, test = D.add_rul(train, test, rul)
    if dep["cv"] is not None:      # deployed LightGBM: |error| of the held-out engines in the cross-validation rounds
        vae = dep["oof_abs_err"]
    else:                          # LSTM: its validation engines
        X, y, g = D.training_set(mpipe, train)
        vae = np.abs(model.predict(X[model.val_idx]) - y[model.val_idx])
    model = M.OnPipeline(model, mpipe, chosen)           # the model keeps its own smoothing (MODEL_EMA_ALPHA)
    pipe = D.Pipeline(train)                             # the monitors' view (EMA_ALPHA)
    fela_acc = None
    if Path(a.fela, "cmapss_FD001.safetensors").exists():
        from p7 import external
        fela = external.Fela(a.fela, train)
        fela_acc = external.acceptance(a.data, fela, out / "02_models")
        print(f"  FELA-PdM acceptance test: FD001 RMSE {fela_acc['FD001']['rmse']} (published 11.16), "
              f"score {fela_acc['FD001']['nasa']:.0f} (published 192) -> {'PASS' if fela_acc['reproduced'] else 'FAIL'}")
        if a.deployed == "fela":
            if not fela_acc["reproduced"]:
                raise SystemExit("FELA-PdM did not reproduce its published result; not deploying it")
            model, vae = fela, None
    elif a.deployed == "fela":
        raise SystemExit(f"FELA-PdM files not found in {a.fela}")
    deployed = "FELA-PdM (pre-trained, published)" if a.deployed == "fela" else chosen
    sm = pipe.transform(train)[1]
    # twin for 'PSI on residuals': fitted on 80% of the training engines, reference = residuals of the other 20%
    tr, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(train, groups=train.unit))
    twin = attribution.Twin(sm[tr]); res_ref = twin.residuals(sm[ho])
    print("3/5 sensor-health monitor"); shs, shr, shp, robust = sensor_health.run(a.data, out / "05_sensor_health", pipe)
    decider = decision.Decider(robust, shr["limits"]["robust"], pipe.sensors)
    print(f"4/5 fleet stream, drift detection and decisions (deployed model: {deployed})")
    dsum, pcal, decs = drift.run(a.data, out / "03_drift", model, pipe, vae, sm, a.drift_seeds, twin, res_ref, decider)
    print("5/5 attribution pilot"); att = attribution.run(a.data, out / "04_attribution", pipe)
    summary(out, s, msum, chosen, dsum, pcal, att, a, time.time() - t, (shs, shr, shp), fela_acc, deployed, decs, (asum, ares), phase, dep)
    print(f"done in {(time.time() - t) / 60:.1f} min -> {out / 'SUMMARY.md'}")


SC = ["conditions", "fault_mode", "conditions_fault", "sensor_drift", "sensor_stuck", "sensor_spikes"]


def summary(out, s, msum, chosen, dsum, pcal, att, a, secs, sh=None, fela_acc=None, deployed=None, decs=None, abl=None, phase=None, dep=None):
    f = lambda v, d=2: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    L = ["# Project 7 - results summary", "",
         f"Seeds: models {a.model_seeds}, drift {a.drift_seeds}. Run time {secs / 60:.1f} min.", "",
         f"**Deployed (monitored) model: {deployed or chosen}.**", "",
         "## 1. Preprocessing (FD001)", "",
         f"- Raw: {s['step0_raw']['rows']:,} rows x {s['step0_raw']['columns']} columns = {s['step0_raw']['numbers']:,} numbers, "
         f"{s['step0_raw']['missing_values']} missing",
         f"- Target capped at {s['step2_target']['cap']}: {s['step2_target']['rows_capped']:,} rows ({s['step2_target']['share_capped']:.1%})",
         f"- Sensors: 21 -> {s['step3_select']['sensors_after']} (dropped {', '.join(s['step3_select']['dropped_symbols'])})",
         f"- EMA noise on engine 1 T50: {s['step5_smooth']['noise_before']} -> {s['step5_smooth']['noise_after']} "
         f"({s['step5_smooth']['reduction']:.0%} less) with alpha {s['step5_smooth']['alpha']} (monitors); "
         f"{s['step5_smooth']['noise_after_model_alpha']} ({s['step5_smooth']['reduction_model_alpha']:.0%} less) with alpha "
         f"{s['step5_smooth']['model_alpha']} (base model)",
         f"- Model input: LightGBM {s['step6_windows']['matrix']} (windows x features); "
         f"LSTM {s['step6_windows']['windows_shape']} (windows x flights x sensors)", "",
         "## 2. Base model (FD001 train, split by engine)", "",
         "| Model | Val RMSE | FD001 test RMSE | FD001 MAE | NASA score | FD003 test RMSE | FD002 test RMSE | FD004 test RMSE | Train s |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m, r in msum.iterrows():
        L.append(f"| {m} | {f(r.val_rmse_mean)} | {f(r.FD001_rmse_mean)} ± {f(r.FD001_rmse_std)} | {f(r.FD001_mae_mean)} | "
                 f"{f(r.FD001_nasa_mean, 0)} | {f(r.FD003_rmse_mean)} | {f(r.FD002_rmse_mean)} | {f(r.FD004_rmse_mean)} | {f(r.train_seconds_mean, 1)} |")
    L += ["", f"Chosen among our models: **{chosen}** (lowest mean test-like validation RMSE: validation engines cut at "
          f"random flights and scored at the cut; test set not used to choose).", ""]
    if dep is not None and dep["cv"] is not None:
        cv, tst = dep["cv"], dep["test"]
        L += ["### Deployed model (the retraining recipe)", "",
              f"1. {cv['folds']}-fold cross-validation by engine (preprocessing fitted on the training folds only): "
              f"held-out RMSE **{cv['cv_rmse_mean']:.2f} ± {cv['cv_rmse_sd']:.2f}** (per fold: {', '.join(f'{x:.2f}' for x in cv['cv_rmse_per_fold'])}). "
              "This is the number a deployment gate compares.",
              f"2. One LightGBM on **{cv['trained_on']}** with {cv['n_trees']} trees (mean of the folds' early-stopping points).", "",
              "| Test set | RMSE | MAE | NASA score |", "|---|---|---|---|"]
        for fd in ("FD001", "FD003", "FD002", "FD004"):
            L.append(f"| {fd} | {f(tst[fd]['rmse'])} | {f(tst[fd]['mae'])} | {f(tst[fd]['nasa'], 0)} |")
        L += ["", "| True remaining flights | Engines | RMSE | MAE | Bias |", "|---|---|---|---|---|"]
        for e in dep["phase"]:
            L.append(f"| {e['phase']} | {e['engines']} | {f(e['rmse'])} | {f(e['mae'])} | {f(e['bias'])} |")
        L += [""]
    if phase is not None:
        L += ["### FD001 test error by phase of engine life (true remaining flights at the scored flight; mean over seeds)", "",
              "Bias > 0: the model says more life is left than there is (late, the riskier side).", "",
              "| Model | True remaining flights | Engines | RMSE | MAE | Bias |", "|---|---|---|---|---|---|"]
        for _, r in phase.iterrows():
            L.append(f"| {r.model} | {r.phase} | {r.engines} | {f(r.rmse)} | {f(r.mae)} | {f(r.bias)} |")
        L += [""]
    if abl is not None:
        asum, ares = abl
        L += ["### Smoothing factor for the base model (LightGBM; chosen on validation, test for information)", "",
              "| alpha | Validation RMSE (test-like) | Validation, every flight | FD001 test RMSE |", "|---|---|---|---|"]
        for _, r in asum.iterrows():
            L.append(f"| {'none (1.0)' if r.alpha == 1.0 else r.alpha} | {r.val_mean:.2f} ± {r.val_sd:.2f} | {r.val_all_flights:.2f} | "
                     f"{r.test_mean:.2f} ± {r.test_sd:.2f} |")
        L += ["", f"Best on validation: alpha = {ares['best_on_validation']} (used for the base model: {C.MODEL_EMA_ALPHA}); "
              f"monitors use alpha = {C.EMA_ALPHA}.", ""]
    if fela_acc:
        L += ["### Pre-trained model FELA-PdM (Lowdown Labs, Hugging Face): acceptance test", "",
              "| Subset | Test RMSE | MAE | NASA score | Published |", "|---|---|---|---|---|"]
        for fd in ("FD001", "FD003", "FD002", "FD004"):
            r = fela_acc[fd]; pub = "RMSE 11.16, score 192" if fd == "FD001" else "(FD001 head, unchanged)"
            L.append(f"| {fd} | {r['rmse']} | {r['mae']} | {r['nasa']:.0f} | {pub} |")
        L += ["", f"Reproduced: **{fela_acc['reproduced']}**. Defect found: {fela_acc['defect']}.", ""]
    L += [
"## 3. Drift detection (calibrated on drift-free streams, seeds 100-104)", "",
          f"Calibrated settings: {json.dumps({k: v for k, v in pcal.items()})}", "",
          "| Scenario | Detector | Labels | Detected | Mean delay (steps) | Fleet changed at detection | Alarms before change | Model MAE before -> after |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in dsum[dsum.setting == "calibrated"].iterrows():
        L.append(f"| {r.scenario} | {r.detector} | {r.labels} | {r.detected_rate:.0%} | {f(r.delay_mean, 0)} | "
                 f"{f(r.fleet_share_at_detection)} | {f(r.false_alarms_mean)} | {f(r.mae_before, 1)} -> {f(r.mae_after, 1)} |")
    L += ["", "### Reducing false alarms: methods compared (calibrated; detected rate / mean delay in steps)", "",
          "| Method | Labels | False alarms, drift-free (default -> calibrated) | " +
          " | ".join(SC) + " |", "|---|---|---|" + "---|" * len(SC)]
    for (det, lab), g in dsum.groupby(["detector", "labels"], sort=False):
        cal, dft = g[g.setting == "calibrated"].set_index("scenario"), g[g.setting == "library default"].set_index("scenario")
        cells = [f"{cal.loc[sc, 'detected_rate']:.0%} / {f(cal.loc[sc, 'delay_mean'], 0)}" for sc in SC]
        L.append(f"| {det} | {lab} | {f(dft.loc['none', 'alarms_total_mean'], 1)} -> {f(cal.loc['none', 'alarms_total_mean'], 1)} | "
                 + " | ".join(cells) + " |")
    nd = dsum[(dsum.scenario == "none")]
    L += ["", "Drift-free scenario, alarms per stream (all false):", ""]
    for _, r in nd.iterrows():
        L.append(f"- {r.setting}: {r.detector} ({r.labels}) {f(r.alarms_total_mean)}")
    L += ["", "## 4. Attribution pilot (preliminary)", "", "```", json.dumps(att, indent=2), "```"]
    if sh is not None:
        shs, shr, shp = sh
        L += ["", "## 5. Sensor-health monitor (which sensor, which engine)", "",
              f"CUSUM limits: {json.dumps({k: round(v, 1) for k, v in shr['limits'].items()})}; "
              f"false-alarm rate on clean test engines: {json.dumps({k: round(v, 3) for k, v in shr['false_alarm_rate_clean_test_engines'].items()})} "
              f"({shr['clean_engines']} engines); {shr['trials_per_cell']} trials per cell.", "",
              "| Method | Fault | Faulty sensors | Engines detected | Median delay (flights) | All faulty sensors flagged | Precision of flagged | Faulty sensors named exactly (top-m) |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in shs.iterrows():
            L.append(f"| {r.method} | {r.fault} | {r.n_faulty} | {r.detected:.0%} | {f(r.delay, 0)} | {r.all_faulty_flagged:.0%} | "
                     f"{f(r.precision)} | {r.top_m_correct:.0%} |")
    if decs is not None:
        L += ["", "## 6. Decisions: what the monitor tells the pipeline to do (test seeds 0-4; rules set on seeds 10-12)", "",
              f"Rules: K={decision.K} (1..K flagged sensors = sensor problem), H={decision.H} flights hold, R={decision.R} engines changed -> RETRAIN.", "",
              "| Scenario | Expected | Correct decision | RETRAIN issued | RETRAIN delay (steps) | Faulty engines recalibrated (T50 named) | Recalibrate delay (flights) | Wrong RECALIBRATE per engine | INVESTIGATE delay | Harm confirmed (DDM) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in decs.iterrows():
            L.append(f"| {r.scenario} | {r.expected} | {r.correct:.0%} | {r.retrain_issued:.0%} | {f(r.retrain_delay, 0)} | "
                     f"{'n/a' if np.isnan(r.faulty_engines_recalibrated) else f'{r.faulty_engines_recalibrated:.0%}'} | {f(r.recal_delay_flights, 0)} | "
                     f"{r.wrong_recal_rate:.1%} | {f(r.investigate_delay, 0)} | {r.harm_confirmed:.0%} |")
    (out / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()