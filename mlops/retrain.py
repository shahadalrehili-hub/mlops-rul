"""Retrain the RUL model on the data production knows + new data, with Abeer's recipe; write a model folder.

    python -m mlops.retrain --data ~/mlops-data/raw --add FD002 --out build/model

What it does (the steps Abeer tested in p7/retrain.py, here as a pipeline step that SAVES the model):
  1. The data the production model was trained on (read from MLflow; FD001 if unknown) + the new subset.
     Keeping the old data matters: a model retrained on FD001 + FD003 only forgets FD002, which the
     production model had learned. Engine ids restart at 1 in every file, so each added subset gets
     +1000, +2000, ...; otherwise two engines would be read as one engine's history.
  2. models.deploy_lgbm: 5-fold cross-validation by engine, then one LightGBM on all engines.
  3. Score the new model on every test set, FD001-FD004.
  4. Write lightgbm.txt, pipeline.joblib and model_card.json to --out, ready for mlops.register_model.

In the simulation the "new data" is a whole NASA training file, every engine run to failure. In service,
labels arrive only when engines fail, so collecting this much data after a RETRAIN takes time.
"""
import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd

from p7 import config as C, data as D, models as M

TESTS = ("FD001", "FD002", "FD003", "FD004")


def production_subsets(tracking_uri):
    """Subsets the production model was trained on, from its MLflow run. ['FD001'] if unknown."""
    try:
        import mlflow
        from mlflow import MlflowClient
        mlflow.set_tracking_uri(tracking_uri)
        c = MlflowClient()
        v = c.get_model_version_by_alias("rul-lightgbm", "production")
        subsets = c.get_run(v.run_id).data.params.get("trained_subsets", "FD001").split(",")
        print(f"Production is version {v.version}, trained on {'+'.join(subsets)}")
        return subsets
    except Exception as e:  # no MLflow or no production model: start from FD001
        print(f"Could not read the production model from MLflow ({type(e).__name__}); starting from FD001")
        return ["FD001"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the NASA C-MAPSS files")
    ap.add_argument("--add", required=True, choices=["FD002", "FD003", "FD004"], help="new data to add to what production was trained on")
    ap.add_argument("--out", default="build/model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    trains, tests = {}, {}
    for fd in TESTS:
        tr, te, rul = D.load(a.data, fd)
        trains[fd], tests[fd] = D.add_rul(tr, te, rul)

    subsets = production_subsets(a.tracking_uri)
    if a.add not in subsets:
        subsets.append(a.add)
    parts = [trains[fd].assign(unit=trains[fd].unit + 1000 * i) for i, fd in enumerate(subsets)]
    new = pd.concat(parts).sort_values(["unit", "cycle"]).reset_index(drop=True)
    print(f"Training on {'+'.join(subsets)}: {new.unit.nunique()} engines, {len(new):,} flights")

    model, pipe, cv, _ = M.deploy_lgbm(new, C.MODEL_EMA_ALPHA, seed=a.seed)
    conditions = 1 if pipe.km is None else int(pipe.km[-1].n_clusters)
    print(f"  CV RMSE {cv['cv_rmse_mean']:.2f} +/- {cv['cv_rmse_sd']:.2f}, {cv['n_trees']} trees, "
          f"{len(pipe.sensors)} sensors, {conditions} operating condition(s)")

    test_scores = {}
    for fd in TESTS:
        Xt, yt, _ = D.last_windows(pipe, tests[fd])
        met, _ = M.evaluate(model, Xt, yt)
        test_scores[fd] = {k: round(float(v), 3) for k, v in met.items()}
        print(f"  {fd} test RMSE {met['rmse']:.2f}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "lightgbm")
    joblib.dump(pipe, out / "pipeline.joblib")
    card = dict(
        chosen_model="LightGBM",
        trained_on=f"{' + '.join(subsets)} training engines (ids + 1000 per added subset)",
        subsets=subsets,
        added_data=a.add,
        deployed=dict(recipe="models.deploy_lgbm: 5-fold CV by engine, then one LightGBM on all engines",
                      cv={**cv, "trained_on": f"{'+'.join(subsets)}, {new.unit.nunique()} engines"},
                      test=test_scores),
        sensors=pipe.sensors, conditions=conditions, window=C.WINDOW, rul_cap=C.RUL_CAP,
        ema_alpha=C.MODEL_EMA_ALPHA, seed=a.seed,
    )
    (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"Model written to {out}/ (lightgbm.txt, pipeline.joblib, model_card.json)")


if __name__ == "__main__":
    main()
