"""What retraining buys: the deployment recipe (models.deploy_lgbm) refitted on FD001 + the new data.

For each change that should trigger RETRAIN, the training engines of the new subset are added to FD001's
(engine ids renumbered so two files never share an id), the whole recipe runs again (5-fold CV by engine,
then one model on all engines), and the retrained model is scored on every test set next to the deployed
FD001-only model.

Optimistic on purpose, and stated as such: it uses ALL training engines of the new subset, every one of them
run to failure. In service the true remaining life of an engine is known only when it fails, so collecting
this many labelled engines after a RETRAIN takes time. The result shows that the model CAN adapt, not how
fast it adapts.
"""
import json
import pandas as pd
from . import config as C, data as D, models as M

CHANGES = {"conditions": "FD002", "fault_mode": "FD003", "conditions_fault": "FD004"}
TESTS = ("FD001", "FD002", "FD003", "FD004")


def run(data_dir, out, before):
    """before: test scores of the deployed FD001-only model, {subset: {"rmse": ...}} (modeling.run)."""
    out.mkdir(parents=True, exist_ok=True)
    trains, tests = {}, {}
    for fd in TESTS:
        tr, te, rul = D.load(data_dir, fd)
        trains[fd], tests[fd] = D.add_rul(tr, te, rul)
    rows = []
    for sc, fd in CHANGES.items():
        new = pd.concat([trains["FD001"], trains[fd].assign(unit=trains[fd].unit + 1000)])
        new = new.sort_values(["unit", "cycle"]).reset_index(drop=True)
        m, pipe, cv, _ = M.deploy_lgbm(new, C.MODEL_EMA_ALPHA, seed=0)
        r = dict(scenario=sc, added=fd, engines=int(new.unit.nunique()), sensors=len(pipe.sensors),
                 conditions=1 if pipe.km is None else int(pipe.km[-1].n_clusters),
                 cv_rmse=round(cv["cv_rmse_mean"], 2), cv_rmse_sd=round(cv["cv_rmse_sd"], 2), trees=cv["n_trees"])
        for t in TESTS:
            Xt, yt, _ = D.last_windows(pipe, tests[t])
            r[f"{t}_before"] = round(float(before[t]["rmse"]), 2)
            r[f"{t}_after"] = round(M.evaluate(m, Xt, yt)[0]["rmse"], 2)
        rows.append(r)
        print(f"  retrained on FD001 + {fd} ({sc}): {fd} test {r[fd + '_before']:.2f} -> {r[fd + '_after']:.2f}, "
              f"FD001 test {r['FD001_before']:.2f} -> {r['FD001_after']:.2f}, CV {r['cv_rmse']:.2f}")
    df = pd.DataFrame(rows); df.to_csv(out / "retrain.csv", index=False)
    (out / "retrain.json").write_text(json.dumps(dict(
        recipe="models.deploy_lgbm on FD001 + all training engines of the new subset (ids + 1000), seed 0",
        caveat="optimistic: all new training engines are run-to-failure; in service labels arrive only at failure",
        rows=rows), indent=2), encoding="utf-8")
    return df
