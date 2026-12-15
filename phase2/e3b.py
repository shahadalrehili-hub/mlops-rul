import itertools
import json
import time

import numpy as np
import pandas as pd

from common import C, S, DR, OUT, CACHE, MODELS, MS, Timer, load_reference, fold_setup, save_stream, \
    load_stream, config_hash, _js
from decide import Flex, overlap
from e1 import to_stream
from metrics import run_level, engine_level

N_ENGINES = (3, 5, 10, 30)
THETAS = (0.5, 0.0)
FOLDS = (("A", "B"), ("B", "A"))
SEEDS = range(5)


def build(pools, seed, n_engines):
    rng = np.random.default_rng(seed)
    a = S.draw(pools["FD001"], C.N_BEFORE, rng)
    b = S.draw(pools["FD001"], C.N_AFTER, rng)
    sds = S.monitored_sd(pools)
    bad = set(rng.choice(len(b), n_engines, replace=False).tolist())
    b = [S.inject_multi(e, sds, rng) if i in bad else e for i, e in enumerate(b)]
    return S._simulate([(e, False) for e in a] + [(e, True) for e in b], rng)


def signature_stats(changed, faulty_units, sensors):
    sigs = [(u, sig) for _, u, sig in changed]
    pairs = [overlap(a, b) for (_, a), (_, b) in itertools.combinations(sigs, 2)]
    fsigs = [(u, sig) for u, sig in sigs if u in faulty_units]
    fpairs = [overlap(a, b) for (_, a), (_, b) in itertools.combinations(fsigs, 2)]
    return dict(changed_engines=len(sigs), changed_faulty=len(fsigs), changed_healthy=len(sigs) - len(fsigs),
                pairs=len(pairs), overlap_mean=float(np.mean(pairs)) if pairs else np.nan,
                overlap_max=float(np.max(pairs)) if pairs else np.nan,
                pairs_at_or_above_theta=int(sum(p >= 0.5 for p in pairs)),
                faulty_pairs=len(fpairs), faulty_overlap_mean=float(np.mean(fpairs)) if fpairs else np.nan,
                faulty_overlap_max=float(np.max(fpairs)) if fpairs else np.nan,
                signatures=[sorted(f"{sensors[j]}{'+' if s > 0 else '-' if s < 0 else '0'}" for j, s in sig) for _, sig in sigs])


def main():
    timer = Timer()
    t_all = time.perf_counter()
    ref = load_reference()
    mon = ref["mon"]
    sensors = MS.load(MODELS / "monitor_v1")["decider"].sensors
    flexes = {th: Flex(sensors, share=th) for th in THETAS}
    runs, engines, sig_rows, check = [], [], [], dict(n5_matches_main=None, reference_identical=0, streams=0)
    for cal_h, eval_h in FOLDS:
        f = timer.run("fold_setup", fold_setup, ref, cal_h, eval_h)
        for n in N_ENGINES:
            for seed in SEEDS:
                df, t0 = timer.run("build", build, f["eval_p"], seed, n)
                st = timer.run("predict", to_stream, df, t0, seed, ref["model"], mon["pipe"])
                st["fold"] = f["fold"]
                alarms = DR.detect(st, mon["thr"], mon["ref"], f["p_cal"], mon["twin"], mon["res_ref"])
                Fl, res = f["dec"].flags(st, with_residuals=True)
                ev = f["dec"].events(st, alarms)
                sc = f"sensor_multi_N{n}"
                path = CACHE / "E3b" / f"{cal_h}{eval_h}" / f"{sc}_seed{seed}"
                save_stream(path, st, Fl, res, alarms, ev,
                            dict(kind="E3b", fold=f["fold"], cal_half=cal_h, eval_half=eval_h, scenario=sc, seed=seed,
                                 R=int(f["dec"].R), fault_sensor="", n_engines=n))
                c = load_stream(path)
                if n == 5:
                    main_c = load_stream(CACHE / "main" / f"{cal_h}{eval_h}" / f"sensor_multi_seed{seed}")
                    same = np.array_equal(main_c["F"], c["F"]) and main_c["events"] == c["events"]
                    check["n5_matches_main"] = same if check["n5_matches_main"] is None else check["n5_matches_main"] and same
                faulty_units = set(c["engines"][c["engines"].faulty_sensors != ""].unit)
                changed = flexes[0.5].changed(c)
                stats = signature_stats(changed, faulty_units, sensors)
                for th, fx in flexes.items():
                    e_v = fx.events(c, 3)
                    if th == 0.5:
                        check["streams"] += 1
                        check["reference_identical"] += int([json.dumps(x, sort_keys=True, default=_js) for x in e_v] ==
                                                            [json.dumps(x, sort_keys=True, default=_js) for x in c["events"]])
                    key = dict(experiment="E3b", variant=f"theta={th}, R fixed", fold=f["fold"], cal_half=cal_h,
                               eval_half=eval_h, scenario=sc, seed=seed, R=3, n_engines=n)
                    rl = run_level(c, e_v)
                    rl["largest_agreeing_group"] = fx.similar_group(c, changed)
                    runs.append(dict(key, **rl, t0=c["t0"], **{k: v for k, v in stats.items() if k != "signatures"}))
                    e = engine_level(c, e_v)
                    for k, v in key.items():
                        e[k] = v
                    engines.append(e)
                sig_rows.append(dict(fold=f["fold"], seed=seed, n_engines=n, signatures=stats["signatures"]))
            print(f"  {cal_h}{eval_h} N={n} done", flush=True)
    d = OUT / "E3b"
    d.mkdir(parents=True, exist_ok=True)
    r = pd.DataFrame(runs)
    r.to_csv(d / "runs.csv", index=False)
    pd.concat(engines).to_csv(d / "engines.csv.gz", index=False)
    (d / "signatures.json").write_text(json.dumps(sig_rows, indent=1, default=_js), encoding="utf-8")
    s = (r.groupby(["n_engines", "variant"])
         .agg(runs=("seed", "size"), false_RETRAIN=("retrain_issued", "sum"),
              changed_faulty_mean=("changed_faulty", "mean"), changed_faulty_max=("changed_faulty", "max"),
              runs_with_3plus_changed_faulty=("changed_faulty", lambda x: int((x >= 3).sum())),
              changed_healthy_mean=("changed_healthy", "mean"),
              faulty_overlap_mean=("faulty_overlap_mean", "mean"), faulty_overlap_max=("faulty_overlap_max", "max"),
              pairs_at_or_above_theta=("pairs_at_or_above_theta", "sum"),
              largest_agreeing_group_max=("largest_agreeing_group", "max")).reset_index())
    s.to_csv(d / "summary.csv", index=False)
    (d / "provenance.json").write_text(json.dumps(dict(
        config_sha256=config_hash(), status="post-hoc exploratory ablation (amendment of 1 Dec 2026)", check=check,
        timing_seconds=dict(timer.t, total=time.perf_counter() - t_all)), indent=2, default=_js), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(json.dumps(check))
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
