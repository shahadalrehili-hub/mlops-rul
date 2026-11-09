"""Move the 'production' label in MLflow: promote a new version through the gate, or roll back.

    python -m mlops.promote --status                # which version has which label
    python -m mlops.promote --candidate 2           # gate + check, then 'production' -> version 2
    python -m mlops.promote --candidate 3 --new-data FD002   # after a retrain on new data
    python -m mlops.promote --rollback              # 'production' -> the version labelled 'previous'

Labels (MLflow aliases):
    production   the version in service
    previous     the version that was in service before it: where a rollback goes

Gate (test RMSE, in flights):
  1. On every subset production was trained on (FD001 at first; FD001+FD002 after a retrain on FD002 ...),
     the candidate may be at most TOLERANCE worse than production: it must not forget what production knows.
  2. With --new-data FDxxx (after a retrain): the candidate must also be better than production on that
     subset's test set by more than TOLERANCE, or the retrain bought nothing.
TOLERANCE is the seed-to-seed spread Abeer measured for the same recipe (about 0.2-0.5 RMSE), so a
difference smaller than that is treated as training noise.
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


def score(client, v, metric=METRIC):
    return client.get_run(v.run_id).data.metrics.get(metric)


def status(client):
    aliases = client.get_registered_model(MODEL_NAME).aliases
    for v in sorted(client.search_model_versions(f"name = '{MODEL_NAME}'"), key=lambda v: int(v.version)):
        labels = [a for a, num in aliases.items() if num == v.version]
        print(f"  version {v.version}: {METRIC} {score(client, v):.2f}   labels: {', '.join(labels) or '-'}")


def promote(client, candidate, tolerance, new_data=None):
    prod = alias_version(client, "production")
    cand = client.get_model_version(MODEL_NAME, str(candidate))
    if prod and prod.version == cand.version:
        raise SystemExit(f"version {cand.version} is already production")

    # 1. gate
    if prod:
        known = client.get_run(prod.run_id).data.params.get("trained_subsets", "FD001").split(",")
        print(f"Gate 1, must not get worse on what production v{prod.version} knows ({'+'.join(known)}):")
        results = []
        for fd in known:
            m = f"{fd}_test_rmse"
            c, p = score(client, cand, m), score(client, prod, m)
            if c is None or p is None:
                raise SystemExit(f"no {m} recorded for v{cand.version} or v{prod.version}")
            results.append((c <= p + tolerance, f"{fd} {c:.2f} <= {p + tolerance:.2f}"))
        if new_data:
            m = f"{new_data}_test_rmse"
            cn, pn = score(client, cand, m), score(client, prod, m)
            if cn is None or pn is None:
                raise SystemExit(f"no {m} recorded for v{cand.version} or v{prod.version}")
            need = pn - tolerance
            print(f"Gate 2, {new_data} must clearly improve: candidate {cn:.2f} vs production {pn:.2f} "
                  f"(must be below {need:.2f})")
            results.append((cn < need, f"{new_data} {cn:.2f} < {need:.2f}"))
        for ok, text in results:
            print(f"  {'PASS' if ok else 'FAIL'}  {text}")
        verdict = "; ".join(text for _, text in results) + f" (vs production v{prod.version})"
        if not all(ok for ok, _ in results):
            client.set_model_version_tag(MODEL_NAME, cand.version, "gate", "failed: " + verdict)
            raise SystemExit(f"GATE FAILED: version {cand.version} stays out of production.")
        verdict = "passed: " + verdict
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
    ap.add_argument("--new-data", choices=["FD002", "FD003", "FD004"], help="subset the candidate was retrained on")
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    if a.candidate is not None:
        promote(client, a.candidate, a.tolerance, a.new_data)
    elif a.rollback:
        rollback(client)
    print("Now:")
    status(client)


if __name__ == "__main__":
    main()
