"""Register Abeer's model v1 in MLflow as version 1 of 'rul-lightgbm' and mark it 'champion'.

    python -m mlops.register_v1                 # MLflow at http://localhost:5001
    python -m mlops.register_v1 --tracking-uri http://other-host:5001

Run once, from the repository root. If the model already has versions, it stops and changes nothing.
The metrics are the ones Abeer measured (results/02_models/model_runs.csv, LightGBM seed 0);
nothing is retrained here.
"""
import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from mlops.messages import messages_to_frame

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "rul-lightgbm"
EXPERIMENT = "rul-model"
ALIAS = "champion"
RUNTIME_LIBS = ["lightgbm", "numpy", "pandas", "scikit-learn", "joblib"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    if client.search_model_versions(f"name = '{MODEL_NAME}'"):
        raise SystemExit(f"'{MODEL_NAME}' already has versions in {a.tracking_uri}; nothing changed.")

    models = Path(a.results) / "02_models" / "models"
    card = json.loads((Path(a.results) / "02_models" / "model_card.json").read_text())
    runs = pd.read_csv(Path(a.results) / "02_models" / "model_runs.csv")
    ref = runs.query("model == 'LightGBM' and seed == 0").iloc[0]

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="v1-baseline-FD001") as run:
        mlflow.set_tags({
            "author": "Abeer",
            "origin": "handoff package (trained by Abeer, not retrained here)",
            "metrics_source": "results/02_models/model_runs.csv, LightGBM seed 0",
        })
        mlflow.log_params({
            "model_type": "LightGBM",
            "trained_on": "FD001 train (80% of engines)",
            "seed": 0,
            "n_sensors": len(card["sensors"]),
            "sensors": ",".join(card["sensors"]),
            "window": card["window"],
            "rul_cap": card["rul_cap"],
            "ema_alpha": card["ema_alpha"],
        })
        mlflow.log_metrics({
            "val_rmse": ref.val_rmse,
            "FD001_test_rmse": ref.FD001_rmse,
            "FD001_test_mae": ref.FD001_mae,
            "FD001_test_nasa": ref.FD001_nasa,
            "FD002_test_rmse": ref.FD002_rmse,
            "FD003_test_rmse": ref.FD003_rmse,
        })
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(ROOT / "mlops" / "rul_model.py"),
            artifacts={
                "booster": str(models / "lightgbm_FD001_seed0.txt"),
                "pipeline": str(models / "pipeline_FD001.joblib"),
                "model_card": str(Path(a.results) / "02_models" / "model_card.json"),
            },
            code_paths=[str(ROOT / "p7"), str(ROOT / "mlops")],
            pip_requirements=[f"{lib}=={version(lib)}" for lib in RUNTIME_LIBS],
            registered_model_name=MODEL_NAME,
        )

    v = info.registered_model_version
    client.set_registered_model_alias(MODEL_NAME, ALIAS, v)
    client.update_model_version(MODEL_NAME, v, description="Baseline: Abeer's LightGBM trained on FD001.")
    print(f"Registered {MODEL_NAME} version {v} (run {run.info.run_id}) with alias '{ALIAS}'.")

    # Check: the registered model predicts exactly like the original files.
    import joblib
    import lightgbm as lgb
    from p7 import data as D

    lines = (Path(a.results) / "03_drift" / "stream_messages_sample.jsonl").read_text().splitlines()
    df = messages_to_frame(lines)
    from_registry = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}").predict(df)
    booster = lgb.Booster(model_file=str(models / "lightgbm_FD001_seed0.txt"))
    pipe = joblib.load(models / "pipeline_FD001.joblib")
    direct = np.clip(booster.predict(D.window_features(pipe.transform(df)[0])), 0, None)
    same = np.allclose(from_registry, direct)
    print(f"Check on {len(df)} sample messages: registry model == original files: {same}")
    if not same:
        raise SystemExit("Registered model does not reproduce the original predictions.")


if __name__ == "__main__":
    main()
