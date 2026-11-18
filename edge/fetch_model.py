"""Download the model labelled 'production' from MLflow into a folder, ready to go into the Docker image.

    python3 -m edge.fetch_model                  # -> build/edge-model/

The folder is a complete MLflow model (the booster, the pipeline, the code it needs and its
requirements.txt), plus two files for the image:
  VERSION                  the version number, so the edge can say which model it runs
  image-requirements.txt   the model's requirements, with the small mlflow-skinny instead of the
                           full mlflow (the server is not needed to load a model), plus pyarrow,
                           which the saved pipeline needs to load
"""
import argparse
import os
import shutil
from importlib.metadata import version
from pathlib import Path

import mlflow
from mlflow import MlflowClient

MODEL_NAME = "rul-lightgbm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="production")
    ap.add_argument("--out", default="build/edge-model")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    v = MlflowClient().get_model_version_by_alias(MODEL_NAME, a.alias)
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}/{v.version}", dst_path=str(out))
    (out / "VERSION").write_text(v.version)
    reqs = [r.replace("mlflow==", "mlflow-skinny==") for r in (out / "requirements.txt").read_text().split()]
    reqs.append(f"pyarrow=={version('pyarrow')}")
    (out / "image-requirements.txt").write_text("\n".join(reqs) + "\n")
    print(f"'{a.alias}' is version {v.version}: downloaded to {out}/")
    for f in sorted(out.iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
