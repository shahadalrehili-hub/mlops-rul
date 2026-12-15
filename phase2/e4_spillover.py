import json

import numpy as np
import pandas as pd

from common import OUT, CACHE, DATA, DR, DE, load_reference, load_stream, config_hash, _js
from metrics import faulty_set
from p7 import data as D, sensor_health as SH

SCENARIOS = ("sensor_drift", "sensor_multi")


def per_engine(c, F, res, sensors, method, rows):
    eng = c["engines"].set_index("unit")
    unit = c["rows"].unit.to_numpy()
    step = c["rows"].step.to_numpy()
    for u, r in eng.iterrows():
        bad = faulty_set(r.faulty_sensors)
        if not bad:
            continue
        idx = np.where(unit == u)[0]
        idx = idx[np.argsort(step[idx])]
        on = step[idx] >= r.onset_step
        if on.sum() == 0 or (~on).sum() == 0:
            continue
        b = np.array([s in bad for s in sensors])
        last = F[idx[-1]]
        healthy_res = np.abs(res[idx][:, ~b])
        rows.append(dict(method=method, scenario=c["scenario"], fold=c["fold"], seed=c["seed"], unit=int(u),
                         n_faulty=int(b.sum()), flagged_faulty=int(last[b].sum()), flagged_healthy=int(last[~b].sum()),
                         healthy_abs_res_before=float(healthy_res[~on].mean()),
                         healthy_abs_res_after=float(healthy_res[on].mean())))


def main():
    ref = load_reference()
    mon = ref["mon"]
    pipe = mon["pipe"]
    train, test, rul = D.load(DATA, "FD001")
    train, _ = D.add_rul(train, test, rul)
    sm_tr = pipe.transform(train)[1]
    L0 = float(np.quantile(SH.heldout_max(train, pipe.sensors, lambda z: SH.Robust(z, iters=0)), SH.FA_TARGET))
    dec0 = DE.Decider(SH.Robust(sm_tr, iters=0), L0, pipe.sensors)
    sensors = pipe.sensors
    rows, patterns = [], []
    for cal_h, eval_h in (("A", "B"), ("B", "A")):
        eval_p = DR.cal_pools(ref["halves"][eval_h], ref["pools"])
        for sc in SCENARIOS:
            for seed in range(5):
                c = load_stream(CACHE / "main" / f"{cal_h}{eval_h}" / f"{sc}_seed{seed}")
                st = DR.make_stream(sc, seed, eval_p, ref["model"], pipe, ref["sd_fault"])
                F0, r0 = dec0.flags(st, with_residuals=True)
                per_engine(c, c["F"], c["res"], sensors, "Tukey (reference)", rows)
                per_engine(c, F0, r0, sensors, "ordinary", rows)
                dec0.R = 3
                for e in dec0.events(st, c["alarms"]):
                    if e["action"] == "RETRAIN":
                        patterns.append(dict(scenario=sc, fold=c["fold"], seed=seed, step=e["step"], sensors=e["sensors"]))
    d = pd.DataFrame(rows)
    out = OUT / "E4"
    d.to_csv(out / "spillover_engines.csv", index=False)
    g = (d.groupby(["scenario", "method"])
         .agg(engines=("unit", "size"), mean_faulty_sensors=("n_faulty", "mean"),
              mean_flagged_faulty=("flagged_faulty", "mean"), mean_flagged_healthy=("flagged_healthy", "mean"),
              share_with_any_healthy_flag=("flagged_healthy", lambda x: float((x > 0).mean())),
              share_with_over_3_flags=("flagged_healthy", lambda x: np.nan),
              healthy_abs_res_before=("healthy_abs_res_before", "mean"),
              healthy_abs_res_after=("healthy_abs_res_after", "mean")).reset_index())
    tot = d.flagged_faulty + d.flagged_healthy
    over = (tot > DE.K).groupby([d.scenario, d.method]).mean().rename("share_with_over_K_flags").reset_index()
    g = g.drop(columns="share_with_over_3_flags").merge(over, on=["scenario", "method"])
    g.to_csv(out / "spillover_summary.csv", index=False)
    (out / "spillover_retrain_patterns.json").write_text(json.dumps(dict(config_sha256=config_hash(), L0=L0,
                                                                         patterns=patterns), indent=2, default=_js),
                                                         encoding="utf-8")
    pd.set_option("display.width", 220)
    print(g.round(3).to_string(index=False))
    print(len(patterns), "RETRAIN patterns;", "examples:", [p["sensors"] for p in patterns[:3]])


if __name__ == "__main__":
    main()
