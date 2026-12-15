import json

import numpy as np
import pandas as pd

from common import OUT, DATA, C, load_reference, config_hash, _js
from p7 import data as D, sensor_health as SH
from p7.sensor_health import FAULTS, N_FAULTY, SEEDS, MIN_AFTER, FA_TARGET, cusum_max, inject

SAVED = OUT.parent / "05_sensor_health" / "sensor_health_runs.csv"


def main():
    mon = load_reference()["mon"]
    pipe = mon["pipe"]
    train, test, rul = D.load(DATA, "FD001")
    train, test = D.add_rul(train, test, rul)
    sens = pipe.sensors
    sym = [C.SYM[s] for s in sens]
    sm_tr = pipe.transform(train)[1]
    sd = train[sens].std()
    makers = {"robust": SH.Robust, "ordinary": lambda z: SH.Robust(z, iters=0)}
    limits = {m: float(np.quantile(SH.heldout_max(train, sens, f), FA_TARGET)) for m, f in makers.items()}
    models = {m: f(sm_tr) for m, f in makers.items()}
    units = [u for u, g in test.groupby("unit") if len(g) >= 30 + MIN_AFTER]
    clean = test[test.unit.isin(units)].reset_index(drop=True)
    rows = []
    for sd_seed in SEEDS:
        rng = np.random.default_rng(100 + sd_seed)
        for kind in FAULTS:
            for m_f in N_FAULTY:
                parts, truth = [], {}
                for u in units:
                    e = clean[clean.unit == u].reset_index(drop=True)
                    onset = int(rng.integers(30, len(e) - MIN_AFTER + 1))
                    bad = list(rng.choice(len(sens), m_f, replace=False))
                    truth[u] = (onset, set(bad))
                    parts.append(inject(e, [sens[j] for j in bad], kind, onset, sd, rng))
                dfb = pd.concat(parts).reset_index(drop=True)
                ub = dfb.unit.to_numpy()
                smb = pipe.transform(dfb)[1]
                for mname, M in models.items():
                    st = cusum_max(M.residuals(smb), ub)
                    lim = limits[mname]
                    for u in units:
                        idx = np.where(ub == u)[0]
                        onset, bad = truth[u]
                        Sx = st[idx]
                        alarm = Sx > lim
                        any_t = np.where(alarm.any(1))[0]
                        pre = any_t[any_t < onset]
                        post = any_t[any_t >= onset]
                        hit = len(post) > 0 and len(pre) == 0
                        flagged = set(np.where(alarm[onset:].any(0))[0]) if hit else set()
                        top = set(np.argsort(-Sx[-1])[:m_f])
                        rows.append(dict(seed=sd_seed, fault=kind, n_faulty=m_f, method=mname, unit=u,
                                         false_alarm_before=len(pre) > 0, detected=hit,
                                         delay=(post[0] - onset) if hit else np.nan,
                                         recall=len(flagged & bad) / m_f if hit else 0.0,
                                         precision=len(flagged & bad) / len(flagged) if flagged else np.nan,
                                         all_found=bad <= flagged, top_m_correct=top == bad,
                                         faulty=",".join(sym[j] for j in sorted(bad)),
                                         n_flagged=len(flagged), n_true_flagged=len(flagged & bad)))
        print("seed", sd_seed, "done", flush=True)
    runs = pd.DataFrame(rows)
    saved = pd.read_csv(SAVED)
    mine = runs[runs.method == "robust"].reset_index(drop=True)[saved.columns]
    sv = saved[saved.method == "robust"].reset_index(drop=True)
    check = {}
    for col in saved.columns:
        a, b = sv[col], mine[col]
        if a.dtype.kind in "fi" and b.dtype.kind in "fi":
            ok = np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
        else:
            ok = bool((a.astype(str).to_numpy() == b.astype(str).to_numpy()).all())
        check[col] = bool(ok)
    d = OUT / "E4"
    d.mkdir(parents=True, exist_ok=True)
    runs.to_csv(d / "isolation_runs.csv", index=False)
    (d / "isolation_provenance.json").write_text(json.dumps(dict(
        config_sha256=config_hash(), limits=limits, robust_rows_match_saved=check,
        robust_rows=len(mine), saved_robust_rows=len(sv)), indent=2, default=_js), encoding="utf-8")
    summarize(runs).to_csv(d / "isolation_summary.csv", index=False)
    print(json.dumps(dict(limits=limits, all_columns_match=all(check.values()))), flush=True)


METRICS = [("detected", "detected", None), ("false alarm before onset", "false_alarm_before", None),
           ("all faulty sensors flagged", "all_found", None), ("sensor precision (pooled)", "n_true_flagged", "n_flagged"),
           ("top-m exactly the faulty sensors", "top_m_correct", None)]


def _sums(g, units, num, den):
    n = g.groupby("unit")[num].sum().reindex(units, fill_value=0).to_numpy(float)
    d = (g.groupby("unit")[den].sum() if den else g.groupby("unit").size()).reindex(units, fill_value=0).to_numpy(float)
    return n, d


def summarize(r, B=2000):
    units = np.sort(r.unit.unique())
    W = np.random.default_rng(0).multinomial(len(units), np.full(len(units), 1 / len(units)), size=B)
    rows = []
    for (f, m), g in r.groupby(["fault", "n_faulty"], sort=False):
        a, b = g[g.method == "robust"], g[g.method == "ordinary"]
        for label, num, den in METRICS:
            na, da = _sums(a, units, num, den)
            nb, db = _sums(b, units, num, den)
            va, vb = na.sum() / da.sum(), nb.sum() / db.sum()
            bs = (W @ nb) / (W @ db) - (W @ na) / (W @ da)
            flat = np.nanmax(bs) - np.nanmin(bs) < 1e-12
            lo, hi = (np.nan, np.nan) if flat else np.nanpercentile(bs, [2.5, 97.5])
            rows.append(dict(fault=f, n_faulty=m, metric=label, tukey=va, ordinary=vb, difference=vb - va,
                             diff_low=lo, diff_high=hi, trials=len(a),
                             interval="not estimable" if flat else "95% cluster bootstrap over engines"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
