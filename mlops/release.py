"""Engineer release (PATCH or MAJOR): the production model and monitor as a new version, without retraining.

    python -m mlops.release --bump patch --note "edge service: faster telemetry"
    python -m mlops.release --bump major --note "new message format"

MINOR versions come from the retrain pipeline (a RETRAIN decision); PATCH and MAJOR are chosen by an
engineer for changes that do not retrain the model: edge or pipeline code, libraries, monitor settings,
or a change that breaks compatibility. The new version records the current git commit.

  1. download the production release (model + monitor) from MLflow
  2. register it with the bumped semver                     -> candidate
  3. release check: it loads and predicts valid remaining lives -> ready (or failed)
There is no gate: the model is the production one, so there is nothing to compare.
Rolling it out is the rollout job's work (Jenkins 'release' starts it when ROLLOUT is ticked).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from mlops import lifecycle as L

ROOT = Path(__file__).resolve().parents[1]


def main():
    import mlflow
    from mlflow import MlflowClient

    from mlops.check_production import check_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--bump", choices=["patch", "major"], required=True)
    ap.add_argument("--note", required=True, help="what changed")
    ap.add_argument("--work", default="build/engineer-release")
    ap.add_argument("--out-file", default="build/registered_version")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    prod = L.alias(client, "production")
    if prod is None:
        raise SystemExit("no production release to start from")
    semver = client.get_model_version(L.MODEL_NAME, str(prod)).tags.get("semver")
    print(f"Starting from production v{prod} ({semver}); {a.bump.upper()} release: {a.note}")

    out_file, work = Path(a.out_file).resolve(), Path(a.work)
    shutil.rmtree(work, ignore_errors=True)
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{L.MODEL_NAME}/{prod}", dst_path=str(work))
    folder = next(work.glob("artifacts/*/deployed.json")).parent

    subprocess.run([sys.executable, "-m", "mlops.register_release", str(folder), "--bump", a.bump,
                    "--note", f"{a.bump.upper()} from v{prod} ({semver}): {a.note}",
                    "--metrics-from-version", str(prod), "--out-file", str(out_file)],
                   cwd=ROOT, check=True)
    version = int(out_file.read_text())

    print("Release check:")
    if check_model(f"models:/{L.MODEL_NAME}/{version}"):
        L.set_status(client, version, "ready", reason=f"{a.bump.upper()}: release check passed")
        print(f"v{version}: ready")
        return
    L.set_status(client, version, "failed", reason="release check failed")
    print(f"v{version}: failed")
    sys.exit(1)


if __name__ == "__main__":
    main()
