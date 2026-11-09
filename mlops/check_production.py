"""Check the model labelled 'production' in MLflow: it loads, and its predictions are sane.

    python -m mlops.check_production                 # MLflow at http://localhost:5001

Jenkins runs this on every build, so a missing or broken production model fails the pipeline.
On success it writes a tag on that model version in MLflow, so the check is visible there too.
check_model() is also used by mlops.promote before a new version is promoted.
"""
import argparse
import os
from pathlib import Path

import mlflow
import numpy as np
from mlflow import MlflowClient

from mlops.messages import messages_to_frame

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "rul-lightgbm"
ALIAS = "production"
MAX_RUL = 150  # trained on remaining life capped at 125 flights; boosted trees can overshoot a little.
               # The check catches broken models (NaN, absurd values), not small overshoots.
SAMPLE = ROOT / "results" / "03_drift" / "stream_messages_sample.jsonl"


def check_model(model_uri, sample=SAMPLE):
    """Load a registered model and run it on the sample messages. Returns True if every check passes."""
    model = mlflow.pyfunc.load_model(model_uri)
    df = messages_to_frame(Path(sample).read_text().splitlines())
    p = np.asarray(model.predict(df), dtype=float)
    checks = {
        "one prediction per message": len(p) == len(df),
        "no missing values": bool(np.isfinite(p).all()),
        f"every prediction between 0 and {MAX_RUL} flights": bool(((p >= 0) & (p <= MAX_RUL)).all()),
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {len(p)} messages, {df.unit.nunique()} engines, predictions {p.min():.1f} to {p.max():.1f} flights")
    return all(checks.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    ap.add_argument("--sample", default=str(SAMPLE))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    v = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    print(f"'{ALIAS}' is {MODEL_NAME} version {v.version} (run {v.run_id})")

    if not check_model(f"models:/{MODEL_NAME}@{ALIAS}", a.sample):
        raise SystemExit(f"Production model version {v.version} failed the check.")

    build = os.environ.get("BUILD_NUMBER")
    client.set_model_version_tag(MODEL_NAME, v.version, "last_check",
                                 f"passed, Jenkins build #{build}" if build else "passed, run by hand")
    print(f"Production model version {v.version} passed.")


if __name__ == "__main__":
    main()
