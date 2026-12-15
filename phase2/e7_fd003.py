import json

import numpy as np
import pandas as pd

from common import C, S, DR, DE, OUT, DATA, _js
from decide import Flex, overlap
from e7 import cache_like
from p7 import data as D, models as M, sensor_health as SH, closed_loop as CL

FD, Q, PCTS = "FD003", 3, (90, 95)


def describe(c, flex, sensors):
    eng = c["engines"].set_index("unit")
    ch = flex.changed(c)
    out = []
    for s, u, sig in ch:
        agree = [v for _, v, b in ch if overlap(sig, b) >= flex.share]
        out.append(dict(step=s, unit=u, source=eng.source[u], source_id=eng.source_id[u],
                        faulty=bool(eng.faulty_sensors[u]), entry=int(eng.entry_step[u]), exit=int(eng.exit_step[u]),
                        flights=int(eng.flights[u]), life_fraction_at_change=round((s - eng.entry_step[u] + 1) / eng.flights[u], 2),
                        signature=sorted(f"{sensors[j]}{'+' if g > 0 else '-' if g < 0 else '0'}" for j, g in sig),
                        agreeing_engines=len(agree)))
    return out


def main():
    trains = {fd: D.load(DATA, fd) for fd in ("FD001", FD)}
    trains = {fd: D.add_rul(tr, te, rul)[0] for fd, (tr, te, rul) in trains.items()}
    pools = {fd: S.engine_pool(DATA, fd, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    halves = S.halves(pools)
    sd = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    old = CL.Monitor(trains["FD001"])
    new = CL.joined(trains["FD001"], trains[FD])
    final, mpipe, cv, oof = M.deploy(M.TREE_MODELS["LightGBM"], new, C.MODEL_EMA_ALPHA, 0)
    model = M.OnPipeline(final, mpipe, "LightGBM")
    thr = float(np.quantile(oof, 0.75))
    base = CL.Monitor(new, old.pipe.sensors, old.k)
    sensors = base.pipe.sensors
    held = SH.heldout_max(new, sensors, lambda z: SH.Robust(z, k=Q))
    rob = SH.Robust(base.ref, k=Q)
    saved = pd.read_csv(OUT / "E7" / f"runs_{FD}.csv")
    report = dict(world=FD, q=Q, calibration={}, retrain_runs=[], check=[])
    for pct in PCTS:
        L = float(np.quantile(held, pct / 100))
        for cal_h, eval_h in DR.FOLDS:
            fold = f"calibrate on {cal_h}, test on {eval_h}"
            cp, ep = halves[cal_h], halves[eval_h]
            cal = [CL.prepare(*CL.mixed_fleet(FD, "none", cp, s, sd), s, model, base.pipe) for s in DR.CAL_SEEDS]
            p = DR.calibrate(cal, thr, base.ref, base.twin, base.res_ref)
            d = DE.Decider(rob, L, sensors)
            d.calibrate_R(cal)
            flex = Flex(sensors)
            cal_desc = []
            for s, st in zip(DR.CAL_SEEDS, cal):
                F, res = d.flags(st, with_residuals=True)
                c = cache_like(st, F, res, {}, "none")
                ch = describe(c, flex, sensors)
                cal_desc.append(dict(seed=s, changed_engines=len(ch), largest_group=flex.similar_group(c),
                                     changed_by_source=pd.Series([x["source"] for x in ch]).value_counts().to_dict(),
                                     engines=ch))
            report["calibration"][f"p={pct}, {fold}"] = dict(L=L, R=d.R, streams=cal_desc)
            for kind in CL.KINDS:
                for seed in range(5):
                    df, t0 = CL.mixed_fleet(FD, kind, ep, seed, sd)
                    st = CL.prepare(df, t0, seed, model, base.pipe)
                    alarms = DR.detect(st, thr, base.ref, p, base.twin, base.res_ref)
                    F, res = d.flags(st, with_residuals=True)
                    c = cache_like(st, F, res, alarms, kind)
                    ev = flex.events(c, d.R)
                    rt = [e for e in ev if e["action"] == "RETRAIN"]
                    s_row = saved[(saved.percentile == pct) & (saved.q == Q) & (saved.fold == fold) &
                                  (saved.scenario == kind) & (saved.seed == seed)]
                    report["check"].append(bool(s_row.retrain_issued.iloc[0]) == bool(rt))
                    if rt:
                        ch = describe(c, flex, sensors)
                        report["retrain_runs"].append(dict(p=pct, fold=fold, scenario=kind, seed=seed, t0=t0, R=d.R,
                                                           retrain_step=rt[0]["step"], pattern=rt[0]["sensors"],
                                                           changed_engines=ch))
            print(f"p={pct} {fold}: R={d.R}", flush=True)
    report["check"] = dict(runs=len(report["check"]), retrain_outcome_matches_E7=sum(report["check"]))
    (OUT / "E7" / "diag_fd003_q3.json").write_text(json.dumps(report, indent=1, default=_js), encoding="utf-8")
    print(json.dumps(report["check"]))
    for r in report["retrain_runs"]:
        src = pd.Series([x["source"] for x in r["changed_engines"]]).value_counts().to_dict()
        faulty = sum(x["faulty"] for x in r["changed_engines"])
        print(r["p"], r["fold"][-12:], r["scenario"], r["seed"], "R", r["R"], "changed", len(r["changed_engines"]), src,
              "faulty", faulty, "pattern", r["pattern"])


if __name__ == "__main__":
    main()
