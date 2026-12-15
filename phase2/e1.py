import argparse
import copy
import json
import time

import numpy as np
import pandas as pd

from common import C, S, DR, OUT, CACHE, Timer, load_reference, fold_setup, save_stream, engine_table, config_hash, _js
from metrics import run_level, engine_level

STAGGERED = dict(m=(2, 3, 4, 5, 6), N=(1, 2, 3, 5, 10, 30, 100), kind=("drift", "stuck"))
SYNCHRONOUS = dict(m=(3, 4, 5), N=(2, 3, 5), kind=("drift", "stuck"))
FOLDS = (("A", "B"), ("B", "A"))
SEEDS = range(5)


def cells():
    out = [("staggered", m, N, k) for k in STAGGERED["kind"] for m in STAGGERED["m"] for N in STAGGERED["N"]]
    out += [("synchronous", m, N, k) for k in SYNCHRONOUS["kind"] for m in SYNCHRONOUS["m"] for N in SYNCHRONOUS["N"]]
    return out


def base_queue(pools, seed):
    rng = np.random.default_rng(seed)
    a = S.draw(pools["FD001"], C.N_BEFORE, rng)
    b = S.draw(pools["FD001"], C.N_AFTER, rng)
    return a, b, rng


def plan(seed, sensors, n_after):
    rng = np.random.default_rng([seed, 2026, 12, 1])
    return dict(order_sensors=[sensors[i] for i in rng.permutation(len(sensors))],
                order_engines=rng.permutation(n_after).tolist(), rng=rng)


def schedule(a, b, rng):
    df, t0 = S._simulate([(e, False) for e in a] + [(e, True) for e in b], copy.deepcopy(rng))
    live = df[df.step >= 0]
    g = live.groupby("engine").agg(entry=("step", "min"), exit=("step", "max"), after=("after", "first"))
    after_ids = g[g.after].index.to_numpy()
    return g, t0, after_ids


def build(cell, seed, pools, sds):
    mode, m, N, kind = cell
    a, b, rng = base_queue(pools, seed)
    p = plan(seed, list(sds.index), len(b))
    bad = sorted(p["order_sensors"][:m])
    info = dict(mode=mode, m=m, N=N, kind=kind, sensors=bad, feasible=True)
    if mode == "staggered":
        frng = np.random.default_rng([seed, 7])
        onsets = [S.onset_of(len(e["rows"]), frng) for e in b]
        chosen = p["order_engines"][:N]
        on = {i: onsets[i] for i in chosen}
    else:
        g, t0, after_ids = schedule(a, b, rng)
        last = int(g.exit.max())
        srng = np.random.default_rng([seed, 11])
        s_star = int(srng.integers(t0, max(t0, last - 40) + 1))
        uid_of = {i: int(after_ids[i]) for i in range(len(b))}
        ok = [i for i in p["order_engines"]
              if g.entry[uid_of[i]] <= s_star - 30 and g.exit[uid_of[i]] >= s_star + 40]
        info.update(s_star=s_star, eligible=len(ok))
        if len(ok) < N:
            info["feasible"] = False
            return None, None, info
        chosen = ok[:N]
        on = {i: s_star - int(g.entry[uid_of[i]]) for i in chosen}
    for i in chosen:
        e = dict(b[i])
        r = e["rows"].copy()
        for s in bad:
            r[s] = S.fault(r[s].to_numpy(dtype=float), kind, on[i], float(sds[s]), None)
        e.update(rows=r, fault=f"corr_{kind}", onset=on[i], bad=",".join(bad))
        b[i] = e
    df, t0 = S._simulate([(e, False) for e in a] + [(e, True) for e in b], rng)
    info["engines"] = sorted(int(i) for i in chosen)
    return df, t0, info


def to_stream(df, t0, seed, model, pipe):
    df = df.rename(columns={"engine": "unit"})
    order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
    sm = pipe.transform(df.iloc[order])[1]
    P = model.predict_df(df.iloc[order])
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
                delayed=(err[o], arrive[o]), engine=DR.per_engine(df, err, steps.max()),
                share_after=df.groupby("step").after.mean(), fault_sensor="")


def name(cell):
    mode, m, N, kind = cell
    return f"sensor_corr_{kind}_{mode}_m{m}_N{N}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--fold", choices=["AB", "BA"])
    a, _ = ap.parse_known_args()
    timer = Timer()
    t_all = time.perf_counter()
    ref = timer.run("load", load_reference)
    mon = ref["mon"]
    todo = [("staggered", 4, 3, "drift")] if a.one else cells()
    folds = FOLDS[:1] if a.one else [f for f in FOLDS if a.fold is None or "".join(f) == a.fold]
    seeds = range(1) if a.one else SEEDS
    runs, engines, log, per_run = [], [], [], []
    for cal_h, eval_h in folds:
        f = timer.run("fold_setup", fold_setup, ref, cal_h, eval_h)
        for cell in todo:
            for seed in seeds:
                t0r = time.perf_counter()
                df, t0, info = timer.run("build", build, cell, seed, f["eval_p"], ref["sds"])
                info.update(fold=f["fold"], seed=seed, cell=name(cell))
                log.append(info)
                if df is None:
                    continue
                st = timer.run("predict", to_stream, df, t0, seed, ref["model"], mon["pipe"])
                st["fold"] = f["fold"]
                alarms = timer.run("detect", DR.detect, st, mon["thr"], mon["ref"], f["p_cal"], mon["twin"], mon["res_ref"])
                Fl, res = timer.run("flags", f["dec"].flags, st, True)
                ev = timer.run("events", f["dec"].events, st, alarms)
                sc = name(cell)
                meta = dict(kind="E1", fold=f["fold"], cal_half=cal_h, eval_half=eval_h, scenario=sc, seed=seed,
                            R=int(f["dec"].R), fault_sensor="", cell=dict(mode=cell[0], m=cell[1], N=cell[2], type=cell[3]),
                            injected=info)
                save_stream(CACHE / "E1" / f"{cal_h}{eval_h}" / f"{sc}_seed{seed}", st, Fl, res, alarms, ev, meta)
                c = dict(engines=engine_table(st), t0=t0, scenario=sc)
                key = dict(experiment="E1", variant="reference", fold=f["fold"], cal_half=cal_h, eval_half=eval_h,
                           scenario=sc, seed=seed, R=int(f["dec"].R), mode=cell[0], m=cell[1], N=cell[2], type=cell[3])
                runs.append(dict(key, **run_level(c, ev), t0=t0))
                e = engine_level(c, ev)
                for k, v in key.items():
                    e[k] = v
                engines.append(e)
                per_run.append(time.perf_counter() - t0r)
            print(f"  {cal_h}{eval_h} {name(cell):40s} {np.mean(per_run[-len(seeds):]) if per_run else 0:.1f}s/run", flush=True)
    d = OUT / ("E1_one_run" if a.one else "E1")
    d.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.fold}" if a.fold else ""
    pd.DataFrame(runs).to_csv(d / f"runs{tag}.csv", index=False)
    if engines:
        pd.concat(engines).to_csv(d / f"engines{tag}.csv.gz", index=False)
    pd.DataFrame(log).to_csv(d / f"injection_log{tag}.csv", index=False)
    (d / f"provenance{tag}.json").write_text(json.dumps(dict(
        config_sha256=config_hash(), runs=len(runs), infeasible=sum(not x["feasible"] for x in log),
        timing_seconds=dict(timer.t, total=time.perf_counter() - t_all,
                            per_run_median=float(np.median(per_run)) if per_run else None)), indent=2, default=_js),
        encoding="utf-8")
    print(json.dumps(dict(runs=len(runs), infeasible=sum(not x["feasible"] for x in log),
                          seconds=dict((k, round(v, 1)) for k, v in timer.t.items()),
                          per_run=round(float(np.median(per_run)), 2) if per_run else None)), flush=True)


if __name__ == "__main__":
    main()
