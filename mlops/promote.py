"""Move the 'production' label in MLflow: promote a new version through the gate, or roll back.

    python -m mlops.promote --status                # which version has which label
    python -m mlops.promote --candidate 2           # gate + check, then 'production' -> version 2
    python -m mlops.promote --rollback              # 'production' -> the version labelled 'previous'

Labels (MLflow aliases):
    production   the version in service
    previous     the version that was in service before it: where a rollback goes

Gate: the candidate's FD001 test RMSE may be at most TOLERANCE flights worse than production's.
TOLERANCE is the seed-to-seed spread Abeer measured for the same recipe (about 0.2-0.5 RMSE), so a
candidate is only rejected when it is worse by more than training noise.
"""
import argparse
import os

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from mlops.check_production import check_model

MODEL_NAME = "rul-lightgbm"
METRIC = "FD001_test_rmse"
TOLERANCE = 0.5


def alias_version(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException:
        return None


def score(client, v):
    return client.get_run(v.run_id).data.metrics.get(METRIC)


def status(client):
    aliases = client.get_registered_model(MODEL_NAME).aliases
    for v in sorted(client.search_model_versions(f"name = '{MODEL_NAME}'"), key=lambda v: int(v.version)):
        labels = [a for a, num in aliases.items() if num == v.version]
        print(f"  version {v.version}: {METRIC} {score(client, v):.2f}   labels: {', '.join(labels) or '-'}")


def promote(client, candidate, tolerance):
    prod = alias_version(client, "production")
    cand = client.get_model_version(MODEL_NAME, str(candidate))
    if prod and prod.version == cand.version:
        raise SystemExit(f"version {cand.version} is already production")

    # 1. gate
    c = score(client, cand)
    if prod:
        p = score(client, prod)
        limit = p + tolerance
        print(f"Gate on {METRIC}: candidate v{cand.version} {c:.2f} vs production v{prod.version} {p:.2f} "
              f"(limit {limit:.2f} = production + {tolerance})")
        if c > limit:
            client.set_model_version_tag(MODEL_NAME, cand.version, "gate", f"failed: {c:.2f} > {limit:.2f}")
            raise SystemExit(f"GATE FAILED: version {cand.version} stays out of production.")
        verdict = f"passed: {c:.2f} <= {limit:.2f} (production v{prod.version} {p:.2f})"
    else:
        verdict = "passed: no production version to compare with"
    print(f"  gate {verdict}")

    # 2. the candidate must load and predict sanely
    print(f"Check candidate v{cand.version} on the sample messages:")
    if not check_model(f"models:/{MODEL_NAME}/{cand.version}"):
        client.set_model_version_tag(MODEL_NAME, cand.version, "gate", "failed: check on sample messages")
        raise SystemExit(f"CHECK FAILED: version {cand.version} stays out of production.")

    # 3. move the labels
    if prod:
        client.set_registered_model_alias(MODEL_NAME, "previous", prod.version)
    client.set_registered_model_alias(MODEL_NAME, "production", cand.version)
    client.set_model_version_tag(MODEL_NAME, cand.version, "gate", verdict)
    if "status" in cand.tags:  # clear an old "rolled back" note
        client.delete_model_version_tag(MODEL_NAME, cand.version, "status")
    print(f"PROMOTED: production -> v{cand.version}" + (f", previous -> v{prod.version}" if prod else ""))


def rollback(client):
    prev = alias_version(client, "previous")
    prod = alias_version(client, "production")
    if prev is None:
        raise SystemExit("no version is labelled 'previous': nothing to roll back to")
    client.set_registered_model_alias(MODEL_NAME, "production", prev.version)
    client.delete_registered_model_alias(MODEL_NAME, "previous")
    if prod:
        client.set_model_version_tag(MODEL_NAME, prod.version, "status", f"rolled back to v{prev.version}")
    print(f"ROLLED BACK: production -> v{prev.version}" + (f" (was v{prod.version})" if prod else ""))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--candidate", type=int, help="version number to promote")
    g.add_argument("--rollback", action="store_true")
    g.add_argument("--status", action="store_true")
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    if a.candidate is not None:
        promote(client, a.candidate, a.tolerance)
    elif a.rollback:
        rollback(client)
    print("Now:")
    status(client)


if __name__ == "__main__":
    main()
