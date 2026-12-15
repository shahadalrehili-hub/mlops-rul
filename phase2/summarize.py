import sys

import pandas as pd

from common import OUT
from metrics import PROCESS, ENGINE_METRICS, prepare, cluster_ratio, paired_diff

GROUPS = {
    "sensor_drift": ["sensor_drift"], "sensor_stuck": ["sensor_stuck"], "sensor_spikes": ["sensor_spikes"],
    "sensor_multi": ["sensor_multi"], "no change": ["none"], "process change": list(PROCESS),
}
KEYS = ["fold", "scenario", "seed", "unit"]


def level_a(runs, ref_name):
    rows = []
    for (exp, var), g in runs.groupby(["experiment", "variant"], sort=False):
        pc, nc = g[g.scenario.isin(PROCESS)], g[~g.scenario.isin(PROCESS)]
        row = dict(experiment=exp, variant=var)
        for h in ("A", "B"):
            p, n = pc[pc.eval_half == h], nc[nc.eval_half == h]
            row[f"RETRAIN recall, test half {h}"] = f"{int(p.retrain_after_t0.sum())}/{len(p)}"
            row[f"premature RETRAIN, test half {h}"] = f"{int(p.retrain_before_t0.sum())}/{len(p)}"
            row[f"false RETRAIN, test half {h}"] = f"{int(n.retrain_issued.sum())}/{len(n)}"
        row["false RETRAIN by scenario"] = ", ".join(f"{s} {int(x)}" for s, x in nc.groupby("scenario").retrain_issued.sum().items() if x) or "none"
        row["RETRAIN delay median"] = pc.retrain_delay.median()
        row["RETRAIN delay IQR"] = f"{pc.retrain_delay.quantile(.25):.0f}-{pc.retrain_delay.quantile(.75):.0f}"
        if var != ref_name:
            ref = runs[runs.variant == ref_name].set_index(["fold", "scenario", "seed"])
            cur = g.set_index(["fold", "scenario", "seed"])
            d = (cur.retrain_delay - ref.retrain_delay.reindex(cur.index)).loc[lambda s: s.index.get_level_values(1).isin(PROCESS)]
            row["paired delay change, median"] = d.median()
            row["runs whose level A outcome changed"] = int(((cur.retrain_issued != ref.retrain_issued.reindex(cur.index)) |
                                                           (cur.retrain_before_t0 != ref.retrain_before_t0.reindex(cur.index))).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def level_bc(eng, ref_name, B=2000):
    eng = prepare(eng)
    ref = eng[eng.variant == ref_name]
    rows = []
    for (exp, var), g in eng.groupby(["experiment", "variant"], sort=False):
        for gname, scs in GROUPS.items():
            cur = g[g.scenario.isin(scs)]
            base = ref[ref.scenario.isin(scs)]
            for label, num, den in ENGINE_METRICS:
                if gname in ("no change", "process change") and not label.startswith("B healthy"):
                    continue
                if cur[den].sum() == 0:
                    continue
                r = cluster_ratio(cur, num, den, B=B)
                row = dict(experiment=exp, variant=var, scenarios=gname, metric=label, value=r["value"],
                           ci_low=r["lo"], ci_high=r["hi"], denominator=r["n"], source_engines=r["clusters"],
                           interval="not estimable (bootstrap collapsed)" if r["collapsed"] else "95% cluster bootstrap")
                if var != ref_name:
                    p = paired_diff(base, cur, num, den, KEYS, B=B)
                    row.update(paired_diff=p["diff"], diff_low=p["lo"], diff_high=p["hi"],
                               diff_interval="not estimable" if p["collapsed"] else "95% cluster bootstrap")
                rows.append(row)
    return pd.DataFrame(rows)


def delays(eng, ref_name):
    eng = prepare(eng)
    f = eng[eng.faulty & (eng.caught > 0)]
    rows = []
    for (exp, var, sc), g in f.groupby(["experiment", "variant", "scenario"], sort=False):
        rows.append(dict(experiment=exp, variant=var, scenario=sc, engines=len(g), delay_median=g.delay.median(),
                         delay_q25=g.delay.quantile(.25), delay_q75=g.delay.quantile(.75)))
    by_left = (eng[eng.faulty].groupby(["experiment", "variant", "scenario", "left_bin"], sort=False)
               .agg(faulty=("caught", "size"), caught=("caught", "sum")).reset_index())
    by_left["caught_rate"] = by_left.caught / by_left.faulty
    return pd.DataFrame(rows), by_left


def main(folder):
    d = OUT / folder
    runs = pd.read_csv(d / "runs.csv")
    eng = pd.read_csv(d / "engines.csv.gz", keep_default_na=False, na_values=[""])
    eng["faulty"] = eng.faulty.astype(bool)
    ref_name = "reference"
    level_a(runs, ref_name).to_csv(d / "summary_level_A.csv", index=False)
    level_bc(eng, ref_name).to_csv(d / "summary_levels_B_C.csv", index=False)
    dl, bl = delays(eng, ref_name)
    dl.to_csv(d / "summary_detection_delay.csv", index=False)
    bl.to_csv(d / "summary_caught_by_flights_left.csv", index=False)
    print("written", d)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cache_experiments")
