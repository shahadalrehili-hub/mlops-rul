"""Check the release that is (or is about to be) in service: it loads and its predictions are valid.

    python -m mlops.check_production

Checks 'rul-release@production', or the newest ready release while nothing is in production yet.
Jenkins runs this on every build and records the result as the version tag 'last_check'.
check_model() is also used before a release is promoted.
"""
import argparse
import os
from pathlib import Path

import mlflow
import numpy as np
from mlflow import MlflowClient

from mlops import lifecycle as L
from mlops.messages import messages_to_frame

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "results" / "03_drift" / "stream_messages_sample.jsonl"


def check_model(model_uri, sample=SAMPLE):
    """Load a registered release and run it on the sample messages. True if every check passes."""
    model = mlflow.pyfunc.load_model(model_uri)
    df = messages_to_frame(Path(sample).read_text().splitlines())
    p = np.asarray(model.predict(df), dtype=float)
    checks = {
        "one prediction per message": len(p) == len(df),
        "no missing values": bool(np.isfinite(p).all()),
        "no negative remaining life": bool((p >= 0).all()),
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {len(p)} messages, {df.unit.nunique()} engines, predictions {p.min():.1f} to {p.max():.1f} flights")
    return all(checks.values())


def release_in_service(client):
    prod = L.alias(client, "production")
    if prod is not None:
        return prod, "production"
    ready = [int(v.version) for v in client.search_model_versions(f"name = '{L.MODEL_NAME}'")
             if v.tags.get("status") == "ready"]
    if not ready:
        raise SystemExit(f"no release of {L.MODEL_NAME} is in production or ready")
    return max(ready), "ready"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    ap.add_argument("--sample", default=str(SAMPLE))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    v, state = release_in_service(client)
    semver = client.get_model_version(L.MODEL_NAME, str(v)).tags.get("semver", "?")
    print(f"Checking {L.MODEL_NAME} v{v} ({semver}, {state})")
    if not check_model(f"models:/{L.MODEL_NAME}/{v}", a.sample):
        raise SystemExit(f"Release v{v} failed the check.")

    build = os.environ.get("BUILD_NUMBER")
    client.set_model_version_tag(L.MODEL_NAME, str(v), "last_check",
                                 f"passed, Jenkins build #{build}" if build else "passed, run by hand")
    print(f"Release v{v} passed.")


if __name__ == "__main__":
    main()
