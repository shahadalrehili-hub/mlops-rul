import argparse
import copy
import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import C, S, DR, OUT, DATA, Timer, load_reference, fold_setup, engine_table, config_hash, _js
from metrics import run_level, engine_level
from p7 import data as D, models as M, closed_loop as CL

SEEDS = range(5)
FOLDS = (("A", "B"), ("B", "A"))
B_BOOT = 2000
MARGINS = (0.05, 0.10)


def simulate(pool_a, pool_b, seed):
    rng = np.random.default_rng(seed)
    a = S.draw(pool_a, C.N_BEFORE, rng)
    b = S.draw(pool_b, C.N_AFTER, rng)
    return S._simulate([(e, False) for e in a] + [(e, True) for e in b], rng)


def features(model, st):
    df = st["df"]
    order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
    W = model.pipe.transform(df.iloc[order])[0]
    X = D.window_features(W)
    out = np.empty_like(X)
    out[order] = X
    return out


def nonInferiority(shift_parts, ctrl_parts, seed=0):
    def pack(parts):
        e = pd.concat(parts)
        g = e.groupby("source_id").agg(se=("se", "sum"), n=("se", "size"))
        return g.se.to_numpy(float), g.n.to_numpy(float)
    se_s, n_s = pack(shift_parts)
    se_c, n_c = pack(ctrl_parts)
    rng = np.random.default_rng(seed)
    ws = rng.multinomial(len(se_s), np.full(len(se_s), 1 / len(se_s)), size=B_BOOT)
    wc = rng.multinomial(len(se_c), np.full(len(se_c), 1 / len(se_c)), size=B_BOOT)
    rel_b = np.sqrt((ws @ se_s) / (ws @ n_s)) / np.sqrt((wc @ se_c) / (wc @ n_c)) - 1
    rmse_s, rmse_c = np.sqrt(se_s.sum() / n_s.sum()), np.sqrt(se_c.sum() / n_c.sum())
    upper = float(np.quantile(rel_b, 0.95))
    return dict(rmse_shift=float(rmse_s), rmse_control=float(rmse_c), relative_difference=float(rmse_s / rmse_c - 1),
                upper_one_sided_95=upper, **{f"non_inferior_at_{int(m * 100)}pct": bool(upper < m) for m in MARGINS})


def c2st(X, y, groups, seed=0, every=5):
    sel = np.arange(len(y)) % every == 0
    X, y, groups = X[sel], y[sel], groups[sel]
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    a = roc_auc_score(y, oof)
    cl = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in cl}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B_BOOT):
        pick = np.concatenate([idx[g] for g in rng.choice(cl, len(cl), replace=True)])
        if len(np.unique(y[pick])) == 2:
            boots.append(roc_auc_score(y[pick], oof[pick]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(auc=float(a), ci_low=float(lo), ci_high=float(hi), visible=bool(lo > 0.5), rows=int(len(y)),
                source_engines=int(len(cl)))


def mmd(Xa, Xb, seed=0, perms=1000):
    Z = np.vstack([Xa, Xb])
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    sq = (Z ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0)
    bw = np.median(d2[np.triu_indices(len(Z), 1)])
    Kx = np.exp(-d2 / bw)
    n = len(Xa)

    def stat(lab):
        a, b = np.where(lab)[0], np.where(~lab)[0]
        kaa = Kx[np.ix_(a, a)]
        kbb = Kx[np.ix_(b, b)]
        return (kaa.sum() - np.trace(kaa)) / (len(a) * (len(a) - 1)) + \
               (kbb.sum() - np.trace(kbb)) / (len(b) * (len(b) - 1)) - 2 * Kx[np.ix_(a, b)].mean()
    lab = np.zeros(len(Z), bool)
    lab[:n] = True
    obs = stat(lab)
    rng = np.random.default_rng(seed)
    null = [stat(rng.permutation(lab)) for _ in range(perms)]
    p = (1 + sum(v >= obs for v in null)) / (perms + 1)
    return dict(mmd2=float(obs), p_value=float(p), significant=bool(p < 0.05), engines_a=int(n), engines_b=int(len(Xb)))


def test_rows(model, st):
    eng = engine_table(st).set_index("unit")
    df = st["df"]
    X = features(model, st)
    joined = df.unit.map(eng.entry_step).to_numpy() > 0
    y = df.after.to_numpy().astype(int)
    src = df.unit.map(eng.source_id).to_numpy()
    keep = joined
    return X[keep], y[keep], src[keep], df.unit.to_numpy()[keep]


def run_option(opt, stuff, timer):
    model, mon, thr, pools_for, fold_info = stuff
    rows_runs, rows_eng, ni_s, ni_c, vis = [], [], [], [], {"shift": [], "control": []}
    for cal_h, eval_h in FOLDS:
        fi = fold_info(cal_h, eval_h)
        for seed in SEEDS:
            for arm in ("control", "shift"):
                pa, pb = pools_for(eval_h, arm)
                df, t0 = simulate(pa, pb, seed)
                st = timer.run("stream", CL.prepare, df, t0, seed, model, mon["pipe"])
                st["fold"] = fi["fold"]
                alarms = DR.detect(st, thr, mon["ref"], fi["p"], mon["twin"], mon["res_ref"])
                ev = fi["dec"].events(st, alarms)
                c = dict(engines=engine_table(st), t0=t0, scenario=f"{opt}_{arm}")
                key = dict(experiment="E6", option=opt, arm=arm, fold=fi["fold"], cal_half=cal_h, eval_half=eval_h,
                           scenario=f"{opt}_{arm}", seed=seed, R=fi["dec"].R)
                rl = run_level(c, ev)
                rl["psi_alarms_after_t0"] = sum(t >= t0 for t in alarms.get(("PSI on residuals", "none needed"), []))
                post = st["df"].after.to_numpy()
                rl["rmse_after_engines"] = float(np.sqrt(np.mean(st["err"][post] ** 2)))
                rows_runs.append(dict(key, **rl, t0=t0))
                e = engine_level(c, ev)
                for k, v in key.items():
                    e[k] = v
                rows_eng.append(e)
                eng = c["engines"].set_index("unit")
                part = pd.DataFrame(dict(source_id=st["df"].unit.map(eng.source_id).to_numpy()[post], se=st["err"][post] ** 2))
                (ni_s if arm == "shift" else ni_c).append(part.assign(source_id=part.source_id + f"|{eval_h}"))
                X, y, src, units = test_rows(model, st)
                vis[arm].append((X, y, np.array([f"{s}|{eval_h}" for s in src]), units, seed, eval_h))
            print(f"  {opt} {fi['fold']} seed {seed} done", flush=True)
    out = dict(non_inferiority=nonInferiority(ni_s, ni_c))
    for arm in ("shift", "control"):
        X = np.vstack([v[0] for v in vis[arm]])
        y = np.concatenate([v[1] for v in vis[arm]])
        g = np.concatenate([v[2] for v in vis[arm]])
        out[f"c2st_{arm}"] = timer.run("c2st", c2st, X, y, g)
        means_a, means_b = [], []
        for Xr, yr, gr, ur, seed, h in vis[arm]:
            for u in np.unique(ur):
                m = ur == u
                (means_b if yr[m][0] == 1 else means_a).append(Xr[m].mean(0))
        out[f"mmd_{arm}"] = timer.run("mmd", mmd, np.array(means_b), np.array(means_a))
    return rows_runs, rows_eng, out


def option_b(timer):
    tr, te, rul = D.load(DATA, "FD002")
    tr, _ = D.add_rul(tr, te, rul)
    final, mpipe, cv, oof = timer.run("retrain", M.deploy, M.TREE_MODELS["LightGBM"], tr, C.MODEL_EMA_ALPHA, 0)
    model = M.OnPipeline(final, mpipe, "LightGBM")
    thr = float(np.quantile(oof, 0.75))
    m = timer.run("monitor", CL.Monitor, tr)
    mon = dict(pipe=m.pipe, ref=m.ref, twin=m.twin, res_ref=m.res_ref)
    km = m.pipe.km
    share = pd.crosstab(tr.unit, D.conditions(tr, km), normalize="index")
    pair = max(itertools.combinations(share.columns, 2), key=lambda p: share[list(p)].sum(1).std())
    pools = {fd: S.engine_pool(DATA, fd, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    halves = S.halves(pools)

    def pair_share(e):
        c = D.conditions(e["rows"], km)
        return float(np.isin(c, pair).mean())
    top = {}
    for h in ("A", "B"):
        pool = halves[h]["FD002"]
        sc = np.array([pair_share(e) for e in pool])
        k = int(np.ceil(len(pool) / 3))
        order = np.argsort(-sc, kind="stable")
        top[h] = ([pool[i] for i in order[:k]], float(sc[order[:k]].mean()), float(sc.mean()))

    def pools_for(h, arm):
        pool = halves[h]["FD002"]
        return pool, (top[h][0] if arm == "shift" else pool)

    cache = {}

    def fold_info(cal_h, eval_h):
        if cal_h not in cache:
            pool = halves[cal_h]["FD002"]
            cal = []
            for s in DR.CAL_SEEDS:
                df, t0 = simulate(pool, pool, s)
                cal.append(CL.prepare(df, t0, s, model, m.pipe))
            p = DR.calibrate(cal, thr, m.ref, m.twin, m.res_ref)
            dec = copy.copy(m.decider)
            dec.calibrate_R(cal)
            cache[cal_h] = dict(fold=f"calibrate on {cal_h}, test on {eval_h}", p=p, dec=dec)
        return cache[cal_h]
    info = dict(model="LightGBM on FD002 training engines only", cv_rmse=cv["cv_rmse_mean"], trees=cv["n_trees"],
                cusum_limit=m.limit, monitor_sensors=list(m.pipe.sensors), condition_pair=[int(x) for x in pair],
                pair_share={h: dict(top_third_mean=top[h][1], half_mean=top[h][2], engines=len(top[h][0])) for h in top})
    return (model, mon, thr, pools_for, fold_info), info


def option_a(timer):
    ref = load_reference()
    mon = ref["mon"]
    model = ref["model"]
    rob = mon["decider"].rob
    b0 = rob.B[:, 0] * np.sign(rob.B[np.argmax(np.abs(rob.B[:, 0])), 0])

    def score(rows):
        e = rows.iloc[:30].assign(unit=1)
        sm = mon["pipe"].transform(e)[1]
        return float(((sm - rob.mu) @ b0).mean())
    top = {}
    for h in ("A", "B"):
        pool = ref["halves"][h]["FD001"]
        sc = np.array([score(e["rows"]) for e in pool])
        k = int(np.ceil(len(pool) / 3))
        order = np.argsort(-sc, kind="stable")
        top[h] = ([pool[i] for i in order[:k]], float(sc[order[:k]].mean()), float(sc.mean()))
    tr, te, rul = D.load(DATA, "FD001")
    tr, _ = D.add_rul(tr, te, rul)
    tr_scores = tr.groupby("unit").apply(lambda g: score(g.reset_index(drop=True)))
    life = tr.groupby("unit").cycle.max()
    corr = float(pd.concat([tr_scores, life], axis=1).corr(method="spearman").iloc[0, 1])

    def pools_for(h, arm):
        pool = ref["halves"][h]["FD001"]
        return pool, (top[h][0] if arm == "shift" else pool)

    cache = {}

    def fold_info(cal_h, eval_h):
        if cal_h not in cache:
            f = fold_setup(ref, cal_h, eval_h, timer)
            cache[cal_h] = dict(fold=f["fold"], p=f["p_cal"], dec=f["dec"])
        return cache[cal_h]
    info = dict(model="deployed FD001 LightGBM and monitor_v1", score="mean projection of the first 30 flights on the "
                "first principal direction of the reference monitor, largest loading positive",
                spearman_score_vs_life_training=corr,
                score_top_third={h: dict(top_third_mean=top[h][1], half_mean=top[h][2], engines=len(top[h][0])) for h in top})
    return (model, mon, mon["thr"], pools_for, fold_info), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--option", choices=["B", "A"], required=True)
    a, _ = ap.parse_known_args()
    timer = Timer()
    t_all = time.perf_counter()
    stuff, info = option_b(timer) if a.option == "B" else option_a(timer)
    print(json.dumps(info, default=_js), flush=True)
    runs, engs, tests = run_option(a.option, stuff, timer)
    d = OUT / "E6"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(runs).to_csv(d / f"runs_{a.option}.csv", index=False)
    pd.concat(engs).to_csv(d / f"engines_{a.option}.csv.gz", index=False)
    r = pd.DataFrame(runs)
    summary = dict(option=a.option, setup=info, checks=tests,
                   decisions={arm: dict(runs=int((r.arm == arm).sum()), RETRAIN=int(r[r.arm == arm].retrain_issued.sum()),
                                        INVESTIGATE_after_t0=int(r[r.arm == arm].investigate_delay.notna().sum()),
                                        harm_confirmed=int(r[r.arm == arm].harm_confirmed.sum()),
                                        rmse_after_engines_mean=float(r[r.arm == arm].rmse_after_engines.mean()))
                              for arm in ("control", "shift")},
                   config_sha256=config_hash(), timing_seconds=dict(timer.t, total=time.perf_counter() - t_all))
    e = pd.concat(engs)
    e["healthy_alerted"] = e.healthy_alerted.astype(str).eq("True")
    for arm in ("control", "shift"):
        summary["decisions"][arm]["healthy_engines_alerted"] = float(e[e.arm == arm].healthy_alerted.mean())
    (d / f"summary_{a.option}.json").write_text(json.dumps(summary, indent=2, default=_js), encoding="utf-8")
    print(json.dumps(dict(checks=tests, decisions=summary["decisions"]), indent=1, default=_js), flush=True)


if __name__ == "__main__":
    main()
