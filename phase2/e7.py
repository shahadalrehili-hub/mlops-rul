import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import C, S, DR, DE, OUT, DATA, Timer, engine_table, config_hash, _js
from decide import Flex
from metrics import run_level, engine_level
from p7 import data as D, models as M, sensor_health as SH, closed_loop as CL

QS = (2, 3, 4)
PCTS = (90, 95, 99)
WORLDS = CL.WORLDS
SAVED = OUT.parent / "06_closed_loop" / "closed_loop_runs.csv"


def cache_like(st, F, res, alarms, kind):
    df = st["df"]
    rows = pd.DataFrame(dict(unit=df.unit.to_numpy(), step=df.step.to_numpy()))
    return dict(rows=rows, engines=engine_table(st), F=F, res=res, alarms=alarms, t0=st["t0"],
                scenario=kind if kind != "none" else "none")


def same(a, b):
    an = a is None or (isinstance(a, float) and np.isnan(a))
    bn = b is None or (isinstance(b, float) and np.isnan(b))
    if an or bn:
        return an and bn
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
        return bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12))
    return str(a) == str(b)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def engine_cusum(st, res, sensor_idx):
    df = st["df"]
    units = df.unit.to_numpy()
    order = np.lexsort((df.step.to_numpy(), units))
    cs = np.empty_like(res)
    cs[order] = SH.cusum_max(res[order], units[order])
    eng = engine_table(st).set_index("unit")
    out = []
    for u, r in eng.iterrows():
        idx = np.where(units == u)[0]
        idx = idx[np.argsort(df.step.to_numpy()[idx])]
        faulty = bool(r.faulty_sensors)
        post = idx[df.step.to_numpy()[idx] >= r.onset_step] if faulty else idx
        pre = idx[df.step.to_numpy()[idx] < r.onset_step] if faulty else idx[:0]
        if not len(post):
            continue
        out.append(dict(unit=int(u), faulty=faulty, source=r.source,
                        cusum_max=float(cs[post].max()),
                        fault_sensor_res_after=float(res[post, sensor_idx].mean()) if faulty else np.nan,
                        fault_sensor_res_before=float(res[pre, sensor_idx].mean()) if faulty and len(pre) else np.nan))
    return out


def healthy_residuals(train, fd, sensors, q):
    units = train.unit.to_numpy()
    rows, maxima = [], []
    for fit, cal in GroupKFold(5).split(train, groups=units):
        fp = SH.fold_pipe(train.iloc[fit], sensors)
        m = SH.Robust(fp.transform(train.iloc[fit])[1], k=q)
        part = train.iloc[cal]
        r = m.residuals(fp.transform(part)[1])
        cond = D.conditions(part, fp.km)
        src = np.where(part.unit.to_numpy() >= 1000, fd, "FD001")
        for s in np.unique(src):
            for cnd in np.unique(cond):
                sel = (src == s) & (cond == cnd)
                if sel.sum() < 30:
                    continue
                for j, name in enumerate(sensors):
                    x = r[sel, j]
                    rows.append(dict(source=s, condition=int(cnd), sensor=name, n=int(sel.sum()), mean=float(x.mean()),
                                     sd=float(x.std()), abs_q99=float(np.quantile(np.abs(x), 0.99))))
        st = SH.cusum_max(r, units[cal])
        mx = pd.DataFrame(st).groupby(units[cal]).max().max(axis=1)
        for u, v in mx.items():
            maxima.append(dict(unit=int(u), source=fd if u >= 1000 else "FD001", cusum_max=float(v)))
    return rows, maxima


def explained(sm, qs):
    z = sm - sm.mean(0)
    s = np.linalg.svd(z, compute_uv=False) ** 2
    return {q: float(s[:q].sum() / s.sum()) for q in qs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=list(WORLDS.values()))
    a, _ = ap.parse_known_args()
    timer = Timer()
    t_all = time.perf_counter()
    trains = {fd: D.load(DATA, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    trains = {fd: D.add_rul(tr, te, rul)[0] for fd, (tr, te, rul) in trains.items()}
    pools = {fd: S.engine_pool(DATA, fd, fd) for fd in trains}
    halves = S.halves(pools)
    sd = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    old = CL.Monitor(trains["FD001"])
    saved = pd.read_csv(SAVED)
    saved = saved[saved.setup == "monitor refitted"]
    worlds = {k: v for k, v in WORLDS.items() if a.world is None or v == a.world}
    out = OUT / "E7"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.world}" if a.world else ""
    runs, engines, cus, verify, res_rows, maxima, info = [], [], [], [], [], [], {}
    fd001_max = []
    for q in QS:
        for v in SH.heldout_max(trains["FD001"], old.pipe.sensors, lambda z, q=q: SH.Robust(z, k=q)):
            fd001_max.append(dict(q=q, cusum_max=float(v)))
    for sc, fd in worlds.items():
        new = CL.joined(trains["FD001"], trains[fd])
        final, mpipe, cv, oof = timer.run("retrain", M.deploy, M.TREE_MODELS["LightGBM"], new, C.MODEL_EMA_ALPHA, 0)
        model = M.OnPipeline(final, mpipe, "LightGBM")
        thr = float(np.quantile(oof, 0.75))
        base = timer.run("monitor", CL.Monitor, new, old.pipe.sensors, old.k)
        sensors = base.pipe.sensors
        held = {q: SH.heldout_max(new, sensors, lambda z, q=q: SH.Robust(z, k=q)) for q in QS}
        robs = {q: SH.Robust(base.ref, k=q) for q in QS}
        limits = {(q, p): float(np.quantile(held[q], p / 100)) for q in QS for p in PCTS}
        info[fd] = dict(trees=cv["n_trees"], cv_rmse=cv["cv_rmse_mean"], reference_limit=base.limit,
                        reference_limit_recomputed=limits[(2, 95)], limits={f"q={q}, p={p}": v for (q, p), v in limits.items()},
                        explained_variance_mixed=explained(base.ref, QS))
        for q in QS:
            rr, mm = healthy_residuals(new, fd, sensors, q)
            res_rows += [dict(r, world=fd, q=q) for r in rr]
            maxima += [dict(m, world=fd, q=q) for m in mm]
        print(f"{fd}: limits", {k: round(v, 1) for k, v in limits.items()}, flush=True)
        for cal_h, eval_h in DR.FOLDS:
            fold = f"calibrate on {cal_h}, test on {eval_h}"
            cp, ep = halves[cal_h], halves[eval_h]
            cal = [timer.run("stream", CL.prepare, *CL.mixed_fleet(fd, "none", cp, s, sd), s, model, base.pipe)
                   for s in DR.CAL_SEEDS]
            p = DR.calibrate(cal, thr, base.ref, base.twin, base.res_ref)
            decs = {}
            for (q, pct), L in limits.items():
                d = DE.Decider(robs[q], L, sensors)
                d.calibrate_R(cal)
                decs[(q, pct)] = d
                info[fd].setdefault("R", {})[f"{fold}, q={q}, p={pct}"] = d.R
            for kind in CL.KINDS:
                for seed in range(5):
                    df, t0 = CL.mixed_fleet(fd, kind, ep, seed, sd)
                    st = timer.run("stream", CL.prepare, df, t0, seed, model, base.pipe)
                    st["fold"] = fold
                    alarms = timer.run("detect", DR.detect, st, thr, base.ref, p, base.twin, base.res_ref)
                    flags_by_q = {}
                    for (q, pct), d in decs.items():
                        F, res = timer.run("flags", d.flags, st, True)
                        flags_by_q.setdefault(q, res)
                        c = cache_like(st, F, res, alarms, kind)
                        ev = timer.run("events", Flex(sensors).events, c, d.R)
                        key = dict(experiment="E7", world=fd, q=q, percentile=pct, variant=f"q={q}, p={pct}",
                                   fold=fold, cal_half=cal_h, eval_half=eval_h, scenario=kind, seed=seed, R=d.R, L=d.lim)
                        runs.append(dict(key, **run_level(c, ev), t0=t0))
                        e = engine_level(c, ev)
                        for k, v in key.items():
                            e[k] = v
                        engines.append(e)
                        if (q, pct) == (2, 95):
                            sc_row = DE.score(kind, seed, st, ev)
                            s_row = saved[(saved.added == fd) & (saved.fold == fold) & (saved.scenario == kind)
                                          & (saved.seed == seed)]
                            diffs = [col for col in sc_row if col in s_row.columns and not same(s_row.iloc[0][col], sc_row[col])]
                            verify.append(dict(world=fd, fold=fold, scenario=kind, seed=seed, differences=diffs))
                    for q, res in flags_by_q.items():
                        for r in engine_cusum(st, res, sensors.index(C.FAULT_SENSOR)):
                            cus.append(dict(r, world=fd, q=q, fold=fold, scenario=kind, seed=seed))
            print(f"  {fd} {fold} done", flush=True)
    pd.DataFrame(runs).to_csv(out / f"runs{tag}.csv", index=False)
    pd.concat(engines).to_csv(out / f"engines{tag}.csv.gz", index=False)
    pd.DataFrame(cus).to_csv(out / f"engine_cusum{tag}.csv.gz", index=False)
    pd.DataFrame(res_rows).to_csv(out / f"healthy_residuals{tag}.csv", index=False)
    pd.DataFrame(maxima).to_csv(out / f"healthy_cusum_maxima{tag}.csv", index=False)
    pd.DataFrame(fd001_max).to_csv(out / "fd001_cusum_maxima.csv", index=False)
    n_diff = sum(bool(v["differences"]) for v in verify)
    (out / f"provenance{tag}.json").write_text(json.dumps(dict(
        config_sha256=config_hash(), worlds=info, verification=dict(runs=len(verify), runs_with_differences=n_diff,
                                                                    details=[v for v in verify if v["differences"]]),
        timing_seconds=dict(timer.t, total=time.perf_counter() - t_all)), indent=2, default=_js), encoding="utf-8")
    print(json.dumps(dict(verified_runs=len(verify), runs_with_differences=n_diff,
                          seconds={k: round(v, 1) for k, v in timer.t.items()})), flush=True)


if __name__ == "__main__":
    main()
