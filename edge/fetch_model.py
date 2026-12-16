"""Download one rul-release version from MLflow into a folder, ready to go into the Docker image.

    python3 -m edge.fetch_model --version 1          # -> build/edge-model/
    python3 -m edge.fetch_model --alias production

The folder is the complete MLflow model (release files, code and requirements.txt), plus:
  VERSION                  MLflow version number, shown on the edge's metrics board
  SEMVER                   release number, e.g. 1.0.0
  image-requirements.txt   the model's requirements with mlflow-skinny instead of the full mlflow
                           (no server is needed to load a model)
"""
import argparse
import os
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

MODEL_NAME = "rul-release"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--version", type=int)
    g.add_argument("--alias")
    ap.add_argument("--out", default="build/edge-model")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    v = (client.get_model_version(MODEL_NAME, str(a.version)) if a.version is not None
         else client.get_model_version_by_alias(MODEL_NAME, a.alias))
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}/{v.version}", dst_path=str(out))
    (out / "VERSION").write_text(v.version)
    (out / "SEMVER").write_text(v.tags.get("semver", "unknown"))
    reqs = [r.replace("mlflow==", "mlflow-skinny==") for r in (out / "requirements.txt").read_text().split()]
    (out / "image-requirements.txt").write_text("\n".join(reqs) + "\n")
    print(f"{MODEL_NAME} v{v.version} ({v.tags.get('semver')}) downloaded to {out}/")


if __name__ == "__main__":
    main()
