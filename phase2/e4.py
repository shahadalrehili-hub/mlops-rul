import json
import time

import numpy as np
import pandas as pd

from common import OUT, CACHE, DATA, S, DR, DE, Timer, load_reference, load_stream, config_hash, _js
from metrics import run_level, engine_level
from p7 import data as D, sensor_health as SH

VARIANTS = (("ordinary projection, L recalibrated", "L0"), ("ordinary projection, reference L", "Lref"))


def ordinary(z):
    return SH.Robust(z, iters=0)


def unit_tests(mon, sm_tr):
    rob = mon["decider"].rob
    ref = SH.Robust(sm_tr)
    ordn = ordinary(sm_tr)
    out = dict(reference_refit_matches_saved=bool(np.allclose(ref.B, rob.B) and np.allclose(ref.s, rob.s)),
               directions_identical=bool(np.allclose(ordn.B, ref.B) and np.allclose(ordn.mu, ref.mu)))
    rng = np.random.default_rng(0)
    Z = sm_tr[rng.choice(len(sm_tr), 500, replace=False)]
    j = 3
    mask = np.zeros_like(Z, dtype=bool)
    mask[:, j] = True
    Z2 = Z.copy()
    Z2[:, j] += 100.0
    others = [i for i in range(Z.shape[1]) if i != j]
    r1, r2 = ordn.residuals(Z, mask), ordn.residuals(Z2, mask)
    n1, n2 = ordn.residuals(Z), ordn.residuals(Z2)
    out["frozen_mask_excludes_sensor"] = bool(np.allclose(r1[:, others], r2[:, others], atol=1e-3))
    out["frozen_mask_zeroes_residual"] = bool(np.all(r1[:, j] == 0) and np.all(r2[:, j] == 0))
    out["without_mask_other_residuals_move"] = bool(not np.allclose(n1[:, others], n2[:, others], atol=1e-3))
    out["max_change_other_sensors_with_mask"] = float(np.abs(r1[:, others] - r2[:, others]).max())
    return out


def main():
    timer = Timer()
    t_all = time.perf_counter()
    ref = load_reference()
    mon = ref["mon"]
    train, test, rul = D.load(DATA, "FD001")
    train, test = D.add_rul(train, test, rul)
    pipe = mon["pipe"]
    sm_tr = pipe.transform(train)[1]
    tests = unit_tests(mon, sm_tr)
    print(json.dumps(tests), flush=True)
    if not all(v for k, v in tests.items() if k != "max_change_other_sensors_with_mask"):
        raise SystemExit("unit tests failed")
    L_ref_check = float(np.quantile(SH.heldout_max(train, pipe.sensors, SH.Robust), SH.FA_TARGET))
    L0 = float(np.quantile(timer.run("heldout", SH.heldout_max, train, pipe.sensors, ordinary), SH.FA_TARGET))
    limits = dict(L0=L0, Lref=float(mon["decider"].lim))
    print("reference L recomputed", L_ref_check, "saved", limits["Lref"], "| ordinary L", L0, flush=True)
    rob0 = ordinary(sm_tr)
    runs, engines, rinfo = [], [], []
    for cal_h, eval_h in (("A", "B"), ("B", "A")):
        cal_p = DR.cal_pools(ref["halves"][cal_h], ref["pools"])
        eval_p = DR.cal_pools(ref["halves"][eval_h], ref["pools"])
        cal = [timer.run("stream", DR.make_stream, "none", s, cal_p, ref["model"], pipe, ref["sd_fault"]) for s in DR.CAL_SEEDS]
        decs = {}
        for name, lk in VARIANTS:
            d = DE.Decider(rob0, limits[lk], pipe.sensors)
            d.calibrate_R(cal)
            decs[name] = d
            rinfo.append(dict(variant=name, cal_half=cal_h, R=d.R, L=limits[lk]))
        for sc in S.SCENARIOS:
            for seed in range(5):
                c = load_stream(CACHE / "main" / f"{cal_h}{eval_h}" / f"{sc}_seed{seed}")
                st = timer.run("stream", DR.make_stream, sc, seed, eval_p, ref["model"], pipe, ref["sd_fault"])
                if len(st["df"]) != len(c["rows"]) or not np.array_equal(st["df"].unit.to_numpy(), c["rows"].unit.to_numpy()):
                    raise SystemExit(f"stream mismatch {sc} {seed}")
                for name, d in decs.items():
                    ev = timer.run("events", d.events, st, c["alarms"])
                    key = dict(experiment="E4", variant=name, fold=c["fold"], cal_half=cal_h, eval_half=eval_h,
                               scenario=sc, seed=seed, R=d.R)
                    runs.append(dict(key, **run_level(c, ev), t0=c["t0"]))
                    e = engine_level(c, ev)
                    for k, v in key.items():
                        e[k] = v
                    engines.append(e)
            print(f"  {cal_h}{eval_h} {sc} done", flush=True)
    base = OUT / "cache_experiments"
    r0 = pd.read_csv(base / "runs.csv")
    e0 = pd.read_csv(base / "engines.csv.gz", keep_default_na=False, na_values=[""])
    d = OUT / "E4"
    d.mkdir(parents=True, exist_ok=True)
    pd.concat([r0[r0.variant == "reference"], pd.DataFrame(runs)]).to_csv(d / "runs.csv", index=False)
    pd.concat([e0[e0.variant == "reference"], pd.concat(engines)]).to_csv(d / "engines.csv.gz", index=False)
    pd.DataFrame(rinfo).to_csv(d / "R_values.csv", index=False)
    (d / "provenance.json").write_text(json.dumps(dict(config_sha256=config_hash(), unit_tests=tests, limits=limits,
                                                       reference_L_recomputed=L_ref_check,
                                                       timing_seconds=dict(timer.t, total=time.perf_counter() - t_all)),
                                                  indent=2, default=_js), encoding="utf-8")


if __name__ == "__main__":
    main()
