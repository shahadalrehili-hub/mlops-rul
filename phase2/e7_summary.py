import json

import numpy as np
import pandas as pd

from common import OUT, MODELS, MS
from metrics import prepare, cluster_ratio
from e7 import auc, explained, QS

KEY = ["world", "q", "percentile"]


def load(name, **kw):
    return pd.concat([pd.read_csv(p, **kw) for p in sorted((OUT / "E7").glob(f"{name}_FD00*.*"))])


def main():
    d = OUT / "E7"
    runs = load("runs")
    eng = load("engines", keep_default_na=False, na_values=[""])
    eng["faulty"] = eng.faulty.astype(str).eq("True")
    eng = prepare(eng)
    cus = load("engine_cusum", keep_default_na=False, na_values=[""])
    cus["faulty"] = cus.faulty.astype(str).eq("True")
    rows = []
    for key, g in runs.groupby(KEY):
        e = eng[(eng[KEY] == pd.Series(key, index=KEY)).all(axis=1)]
        row = dict(zip(KEY, key), L=g.L.iloc[0], R_values=",".join(str(x) for x in sorted(g.R.unique())))
        nc = g[g.scenario == "none"]
        row["false RETRAIN, no change"] = f"{int(nc.retrain_issued.sum())}/{len(nc)}"
        row["false RETRAIN, sensor faults"] = f"{int(g[g.scenario != 'none'].retrain_issued.sum())}/{(g.scenario != 'none').sum()}"
        h = e[e.scenario == "none"]
        r = cluster_ratio(h, "healthy_alerted", "is_healthy")
        row["healthy engines alerted (no change)"] = r["value"]
        row["healthy alerted CI"] = "not estimable" if r["collapsed"] else f"{r['lo']:.3f}-{r['hi']:.3f}"
        for kind in ("sensor_drift", "sensor_stuck", "sensor_spikes"):
            f = e[e.scenario == kind]
            c = cluster_ratio(f, "caught", "is_faulty")
            row[f"{kind} caught"] = c["value"]
            row[f"{kind} caught CI"] = "not estimable" if c["collapsed"] else f"{c['lo']:.2f}-{c['hi']:.2f}"
            row[f"{kind} delay median"] = f[f.caught > 0].delay.median()
            row[f"{kind} overall precision"] = f.named_true.sum() / max(f.named_total.sum(), 1)
            row[f"{kind} healthy alerted"] = f[~f.faulty].healthy_alerted.mean()
            cc = cus[(cus[KEY[:2]] == pd.Series(key[:2], index=KEY[:2])).all(axis=1) & (cus.scenario == kind)]
            row[f"{kind} CUSUM-max AUC faulty vs healthy"] = auc(cc[cc.faulty].cusum_max, cc[~cc.faulty].cusum_max)
        rows.append(row)
    pd.DataFrame(rows).to_csv(d / "summary_by_setting.csv", index=False)
    res = load("healthy_residuals")
    (res.groupby(["world", "q", "source"]).agg(sd_mean=("sd", "mean"), abs_q99_mean=("abs_q99", "mean"),
                                               abs_mean_offset=("mean", lambda x: float(np.abs(x).mean())))
     .reset_index().to_csv(d / "summary_healthy_residuals_by_source.csv", index=False))
    (res.groupby(["world", "q", "source", "condition"]).agg(sd_mean=("sd", "mean"), abs_mean_offset=("mean", lambda x: float(np.abs(x).mean())))
     .reset_index().to_csv(d / "summary_healthy_residuals_by_condition.csv", index=False))
    mx = load("healthy_cusum_maxima")
    fd1 = pd.read_csv(d / "fd001_cusum_maxima.csv").assign(world="FD001 alone", source="FD001")
    allm = pd.concat([mx, fd1])
    (allm.groupby(["world", "q", "source"]).cusum_max.describe(percentiles=[.5, .9, .95, .99])
     .reset_index().to_csv(d / "summary_healthy_cusum_maxima.csv", index=False))
    fa = (cus[cus.faulty].groupby(["world", "q", "scenario"])
          .agg(engines=("unit", "size"), fault_sensor_res_before=("fault_sensor_res_before", "mean"),
               fault_sensor_res_after=("fault_sensor_res_after", "mean")).reset_index())
    fa.to_csv(d / "summary_faulty_residuals.csv", index=False)
    prov = {}
    for p in sorted(d.glob("provenance_FD00*.json")):
        x = json.loads(p.read_text(encoding="utf-8"))
        prov.update({w: dict(explained_variance_mixed=v["explained_variance_mixed"], verification=x["verification"]["runs_with_differences"])
                     for w, v in x["worlds"].items()})
    prov["FD001 alone"] = dict(explained_variance=explained(MS.load(MODELS / "monitor_v1")["ref"], QS))
    (d / "summary_world_info.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("written", d)


if __name__ == "__main__":
    main()
