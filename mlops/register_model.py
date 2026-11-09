"""Register a trained model folder in MLflow as a NEW version of 'rul-lightgbm', with no label.

    python -m mlops.register_model models/v2 --author Abeer --note "5-fold CV recipe, all 100 FD001 engines"

The folder holds three files that always travel together:
    lightgbm.txt      the LightGBM booster
    pipeline.joblib   the preprocessing fitted with it
    model_card.json   how it was trained and how it scored (written by Abeer's p7 code)

Registering does not put the model in service: mlops.promote decides that, after the gate.
The new version number is also written to <folder>/registered_version for the Jenkins retrain job.
"""
import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "rul-lightgbm"
EXPERIMENT = "rul-model"
RUNTIME_LIBS = ["lightgbm", "numpy", "pandas", "scikit-learn", "joblib"]


def card_metrics(card):
    """Test scores from a model card. Abeer's newer cards keep them under 'deployed'."""
    dep = card.get("deployed", {})
    m = {f"{fd}_test_rmse": s["rmse"] for fd, s in dep.get("test", {}).items()}
    if "FD001" in dep.get("test", {}):
        m["FD001_test_mae"] = dep["test"]["FD001"]["mae"]
        m["FD001_test_nasa"] = dep["test"]["FD001"]["nasa"]
    if dep.get("cv"):
        m["cv_rmse"] = dep["cv"]["cv_rmse_mean"]
        m["cv_rmse_sd"] = dep["cv"]["cv_rmse_sd"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder with lightgbm.txt, pipeline.joblib, model_card.json")
    ap.add_argument("--author", required=True)
    ap.add_argument("--note", default="", help="one line saved as the version description")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    folder = Path(a.folder)
    files = {"booster": folder / "lightgbm.txt", "pipeline": folder / "pipeline.joblib",
             "model_card": folder / "model_card.json"}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    card = json.loads(files["model_card"].read_text())
    metrics = card_metrics(card)
    if "FD001_test_rmse" not in metrics:
        raise SystemExit("model_card.json has no FD001 test score; the gate needs it")

    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    run_name = f"retrain-FD001+{card['added_data']}" if card.get("added_data") else f"{folder.name}-{card.get('chosen_model', 'model')}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"author": a.author, "source_folder": str(folder)})
        mlflow.log_params({
            "model_type": card.get("chosen_model", "LightGBM"),
            "recipe": card.get("deployed", {}).get("recipe", "n/a")[:250],
            "trained_on": card.get("deployed", {}).get("cv", {}).get("trained_on", card.get("trained_on", "n/a")),
            "trained_subsets": ",".join(card.get("subsets", ["FD001"])),
            "n_sensors": len(card["sensors"]),
            "sensors": ",".join(card["sensors"]),
            "window": card["window"],
            "rul_cap": card["rul_cap"],
            "ema_alpha": card["ema_alpha"],
        })
        mlflow.log_metrics(metrics)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(ROOT / "mlops" / "rul_model.py"),
            artifacts={k: str(p) for k, p in files.items()},
            code_paths=[str(ROOT / "p7"), str(ROOT / "mlops")],
            pip_requirements=[f"{lib}=={version(lib)}" for lib in RUNTIME_LIBS],
            registered_model_name=MODEL_NAME,
        )
    v = info.registered_model_version
    if a.note:
        MlflowClient().update_model_version(MODEL_NAME, v, description=a.note)
    (folder / "registered_version").write_text(str(v))  # read by the Jenkins retrain job
    print(f"Registered {MODEL_NAME} version {v} (run {run.info.run_id}), no label yet.")
    print(f"  FD001 test RMSE {metrics['FD001_test_rmse']:.2f}")
    added = f" --new-data {card['added_data']}" if card.get("added_data") else ""
    print(f"Next: python -m mlops.promote --candidate {v}{added}")


if __name__ == "__main__":
    main()
