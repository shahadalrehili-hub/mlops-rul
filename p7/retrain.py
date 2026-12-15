import json
import pandas as pd
from . import config as C, data as D, models as M

CHANGES = {"conditions": "FD002", "fault_mode": "FD003", "conditions_fault": "FD004"}
TESTS = ("FD001", "FD002", "FD003", "FD004")


def run(data_dir, out, before, model_name="LightGBM"):
    out.mkdir(parents=True, exist_ok=True)
    cls = M.TREE_MODELS[model_name]
    trains, tests = {}, {}
    for fd in TESTS:
        tr, te, rul = D.load(data_dir, fd)
        trains[fd], tests[fd] = D.add_rul(tr, te, rul)

    rows = []
    for sc, fd in CHANGES.items():
        added = trains[fd].assign(unit=trains[fd].unit + 1000)
        new = pd.concat([trains["FD001"], added]).sort_values(["unit", "cycle"]).reset_index(drop=True)
        m, pipe, cv, _ = M.deploy(cls, new, C.MODEL_EMA_ALPHA, seed=0)
        r = dict(scenario=sc, added=fd, model=model_name, engines=int(new.unit.nunique()), sensors=len(pipe.sensors),
                 conditions=1 if pipe.km is None else int(pipe.km[-1].n_clusters),
                 cv_rmse=round(cv["cv_rmse_mean"], 2), cv_rmse_sd=round(cv["cv_rmse_sd"], 2), trees=cv["n_trees"])
        for t in TESTS:
            Xt, yt, _ = D.last_windows(pipe, tests[t])
            r[f"{t}_before"] = round(float(before[t]["rmse"]), 2)
            met = M.evaluate(m, Xt, yt)[0]
            r[f"{t}_r2_before"] = round(float(before[t]["r2"]), 3)
            r[f"{t}_after"] = round(met["rmse"], 2)
            r[f"{t}_r2_after"] = round(met["r2"], 3)
        rows.append(r)
        print(f"  retrained {model_name} on FD001 + {fd} ({sc}): {fd} test {r[fd + '_before']:.2f} -> "
              f"{r[fd + '_after']:.2f}, FD001 test {r['FD001_before']:.2f} -> {r['FD001_after']:.2f}, "
              f"CV {r['cv_rmse']:.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "retrain.csv", index=False)
    info = dict(recipe=f"models.deploy({model_name}) on FD001 + all training engines of the new subset "
                       "(ids + 1000), seed 0",
                caveat="optimistic: all new training engines are run-to-failure; in service labels arrive only "
                       "at failure",
                rows=rows)
    (out / "retrain.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return df