"""Register a release folder (model + monitor) as one new version of 'rul-release', state candidate.

    python -m mlops.register_release results/02_models/models --semver 1.0.0 --note "Baseline release"
    python -m mlops.register_release build/release --bump minor --note "Retrained on FD001 + FD002"

The folder holds deployed.json, the model file, its pipeline and the monitor (monitor_v*.joblib/.json),
and retrain_report.json when it comes from a retrain. Registering does not deploy anything.
"""
import argparse
import json
import os
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from mlops import lifecycle as L

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "rul-release"
RUNTIME_LIBS = ["lightgbm", "xgboost", "numpy", "pandas", "scikit-learn", "joblib", "pyarrow"]


def release_files(folder):
    info = json.loads((folder / "deployed.json").read_text())
    monitors = sorted(folder.glob("monitor_v*.joblib"))
    required = [folder / info["file"], folder / info["pipeline"], *monitors]
    missing = [str(p) for p in required if not p.exists()]
    if missing or not monitors:
        raise SystemExit(f"incomplete release folder {folder}: missing {missing or 'monitor_v*.joblib'}")
    return info


def release_metrics(folder):
    """Test scores: from retrain_report.json after a retrain, else from the model card of the first release,
    else None (a release folder downloaded from MLflow may have neither)."""
    report = folder / "retrain_report.json"
    if report.exists():
        r = json.loads(report.read_text())
        m = {f"{fd}_test_rmse": s["after"] for fd, s in r["test_rmse"].items()}
        m.update({f"{fd}_baseline_rmse": s["before"] for fd, s in r["test_rmse"].items()})
        m["cv_rmse"] = r["cv_rmse"]
        return m, "FD001 + " + " + ".join(fd for fd in r["test_rmse"] if fd != "FD001")
    card_file = folder.parent / "model_card.json"
    if not card_file.exists():
        return None, None
    card = json.loads(card_file.read_text())["deployed"]
    m = {f"{fd}_test_rmse": s["rmse"] for fd, s in card["test"].items()}
    m["cv_rmse"] = card["cv"]["cv_rmse_mean"]
    return m, "FD001"


def next_semver(client, bump):
    """The production release's semver, bumped; skipping numbers already taken (e.g. by a failed release).
    Without a production release: the latest semver, bumped. The first release is 1.0.0."""
    versions = client.search_model_versions(f"name = '{L.MODEL_NAME}'")
    taken = {tuple(int(x) for x in v.tags["semver"].split(".")) for v in versions if v.tags.get("semver")}
    if not taken:
        return "1.0.0"
    prod = [tuple(int(x) for x in v.tags["semver"].split(".")) for v in versions
            if v.tags.get("status") == "production" and v.tags.get("semver")]
    major, minor, patch = prod[0] if prod else max(taken)
    while True:
        major, minor, patch = {"major": (major + 1, 0, 0), "minor": (major, minor + 1, 0),
                               "patch": (major, minor, patch + 1)}[bump]
        if (major, minor, patch) not in taken:
            return f"{major}.{minor}.{patch}"


def git_commit():
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"][:12]
    out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def pinned(libs):
    out = []
    for lib in libs:
        try:
            out.append(f"{lib}=={version(lib)}")
        except PackageNotFoundError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--semver", help="explicit version, e.g. 1.0.0")
    g.add_argument("--bump", choices=["major", "minor", "patch"])
    ap.add_argument("--note", default="")
    ap.add_argument("--author", default=f"Jenkins build #{os.environ['BUILD_NUMBER']}" if os.environ.get("BUILD_NUMBER") else "manual")
    ap.add_argument("--out-file", default="build/registered_version")
    ap.add_argument("--metrics-from-version", type=int,
                    help="same model as this version (PATCH/MAJOR without retraining): copy its scores if the folder has none")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    folder = Path(a.folder).resolve()
    info = release_files(folder)
    metrics, trained_on = release_metrics(folder)

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    if metrics is None:
        if a.metrics_from_version is None:
            raise SystemExit(f"no scores in {folder}: retrain_report.json or ../model_card.json, or --metrics-from-version")
        source = client.get_model_version(L.MODEL_NAME, str(a.metrics_from_version))
        metrics = client.get_run(source.run_id).data.metrics
        trained_on = source.tags.get("trained_on", "unknown")
    semver = a.semver or next_semver(client, a.bump)
    commit = git_commit()

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"release-{semver}") as run:
        mlflow.set_tags({"author": a.author, "git_commit": commit})
        mlflow.log_params({"semver": semver, "model_type": info["model"], "trained_on": trained_on})
        mlflow.log_metrics(metrics)
        logged = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(ROOT / "mlops" / "release_model.py"),
            artifacts={"release": str(folder)},
            code_paths=[str(ROOT / "p7"), str(ROOT / "mlops")],
            pip_requirements=pinned(RUNTIME_LIBS),
            registered_model_name=L.MODEL_NAME,
        )
    v = logged.registered_model_version
    for key, value in {"semver": semver, "git_commit": commit, "author": a.author,
                       "model_type": info["model"], "trained_on": trained_on}.items():
        client.set_model_version_tag(L.MODEL_NAME, v, key, value)
    if a.note:
        client.update_model_version(L.MODEL_NAME, v, description=a.note)
    L.set_status(client, v, "candidate")

    out = Path(a.out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(str(v))
    print(f"Registered {L.MODEL_NAME} v{v} ({semver}, {info['model']}, trained on {trained_on}, commit {commit}): candidate")


if __name__ == "__main__":
    main()
