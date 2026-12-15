import json
import time

import numpy as np
import pandas as pd

from common import (C, S, DR, DE, SAVED, OUT, CACHE, Timer, load_reference, fold_setup, save_stream, config_hash, _js)

FOLDS = (("A", "B"), ("B", "A"))
SEEDS = range(5)


def same(a, b):
    a_nan = a is None or (isinstance(a, float) and np.isnan(a))
    b_nan = b is None or (isinstance(b, float) and np.isnan(b))
    if a_nan or b_nan:
        return a_nan and b_nan
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
        return bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12))
    return str(a) == str(b)


def compare_rows(saved, new):
    diffs = []
    for col in saved.index:
        if not same(saved[col], new.get(col)):
            diffs.append(dict(column=col, saved=saved[col], new=new.get(col)))
    return diffs


def compare_calibration(saved, p_cal, R):
    out = []
    for k, v in saved.items():
        nv = R if k == "R" else p_cal.get(k)
        if not same(v, nv):
            out.append(dict(key=k, saved=v, new=nv))
    return out


def main():
    timer = Timer()
    t_all = time.perf_counter()
    ref = timer.run("load", load_reference)
    saved_runs = pd.read_csv(SAVED / "decision_runs.csv")
    saved_cfg = json.loads((SAVED / "drift_config.json").read_text(encoding="utf-8"))
    saved_dev = [json.loads(l) for l in (SAVED / "decisions_seed0.jsonl").read_text(encoding="utf-8").splitlines()]
    mon = ref["mon"]
    report = dict(config_sha256=config_hash(), folds={}, runs=[], events_seed0=None)
    rows, dev, per_run_time = [], {}, []
    for cal_h, eval_h in FOLDS:
        f = fold_setup(ref, cal_h, eval_h, timer)
        cal_diff = compare_calibration(saved_cfg["folds"][f["fold"]], f["p_cal"], f["dec"].R)
        report["folds"][f["fold"]] = dict(R=f["dec"].R, psi_res=f["p_cal"]["psi_res"], calibration_differences=cal_diff)
        print(f["fold"], "R", f["dec"].R, "psi_res", round(f["p_cal"]["psi_res"], 6), "differences", len(cal_diff), flush=True)
        for i, st in enumerate(f["cal"]):
            F, res = f["dec"].flags(st, with_residuals=True)
            save_stream(CACHE / "cal" / f"{cal_h}" / f"seed{DR.CAL_SEEDS[i]}", st, F, res, {}, [],
                        dict(kind="calibration", half=cal_h, seed=int(DR.CAL_SEEDS[i])))
        for sc in S.SCENARIOS:
            for seed in SEEDS:
                t0 = time.perf_counter()
                st = timer.run("stream", DR.make_stream, sc, seed, f["eval_p"], ref["model"], mon["pipe"], ref["sd_fault"])
                st["fold"] = f["fold"]
                alarms = timer.run("detect", DR.detect, st, mon["thr"], mon["ref"], f["p_cal"], mon["twin"], mon["res_ref"])
                F, res = timer.run("flags", f["dec"].flags, st, True)
                ev = timer.run("events", f["dec"].events, st, alarms)
                row = DE.score(sc, seed, st, ev)
                rows.append(row)
                if seed == 0 and cal_h == "A":
                    dev[sc] = ev
                save_stream(CACHE / "main" / f"{cal_h}{eval_h}" / f"{sc}_seed{seed}", st, F, res, alarms, ev,
                            dict(kind="main", fold=f["fold"], cal_half=cal_h, eval_half=eval_h, scenario=sc, seed=seed,
                                 R=int(f["dec"].R), fault_sensor=C.FAULT_SENSOR))
                saved = saved_runs[(saved_runs.scenario == sc) & (saved_runs.seed == seed) & (saved_runs.fold == f["fold"])]
                diffs = compare_rows(saved.iloc[0], row) if len(saved) == 1 else [dict(column="row", saved=len(saved), new=1)]
                report["runs"].append(dict(fold=f["fold"], scenario=sc, seed=seed, correct=bool(row["correct"]),
                                           n_differences=len(diffs), differences=diffs))
                per_run_time.append(time.perf_counter() - t0)
                print(f"  {sc:16s} seed {seed}: correct {row['correct']!s:5s} differences {len(diffs)}"
                      f"  {per_run_time[-1]:.1f}s", flush=True)
    new_dev = [dict(scenario=sc, **e) for sc, ev in dev.items() for e in ev]
    a = [json.dumps(e, sort_keys=True, default=_js) for e in saved_dev]
    b = [json.dumps(e, sort_keys=True, default=_js) for e in new_dev]
    report["events_seed0"] = dict(saved=len(a), new=len(b), identical=a == b,
                                  first_mismatch=next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None))
    pd.DataFrame(rows).to_csv(OUT / "reproduced_decision_runs.csv", index=False)
    report["timing_seconds"] = dict(timer.t, total=time.perf_counter() - t_all,
                                    per_run_median=float(np.median(per_run_time)), per_run_max=float(np.max(per_run_time)))
    n_bad = sum(r["n_differences"] > 0 for r in report["runs"])
    report["summary"] = dict(runs=len(report["runs"]), runs_with_differences=n_bad,
                             correct_new=int(sum(r["correct"] for r in report["runs"])),
                             correct_saved=int(saved_runs.correct.sum()))
    (OUT / "reproduction_report.json").write_text(json.dumps(report, indent=2, default=_js), encoding="utf-8")
    print(json.dumps(report["summary"]), json.dumps(report["events_seed0"]), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
