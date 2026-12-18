"""Quality gate for a retrained release: is it at least as good on the old engines and better on the new ones?

    python -m mlops.gate --version 3
    python -m mlops.gate --version 3 --max-regression 0.5 --min-gain 0.5

Reads the test scores registered with the release (from retrain_report.json, see register_release):
  FD001_test_rmse / FD001_baseline_rmse   the new / the production model on the original engines
  FDxxx_test_rmse / FDxxx_baseline_rmse   the same on the engines of the new kind
Passes when
  FD001:  new - production <= max_regression   (no real loss on the original fleet)
  FDxxx:  production - new  > min_gain         (a real improvement where the fleet changed)
and the release check passes (it loads and predicts valid remaining lives on the sample messages).
candidate -> ready if it passes, candidate -> failed (with the reason) if not.
The thresholds are in flights of RMSE (default 0.5 both), to be confirmed with the model owner.
"""
import argparse
import json
import os
import sys

BASE = "FD001"


def evaluate(metrics, max_regression=0.5, min_gain=0.5):
    """(passed, lines) from the registered metrics of a retrained release."""
    lines, ok = [], True
    new_kinds = sorted(k.split("_")[0] for k in metrics if k.endswith("_baseline_rmse") and not k.startswith(BASE))
    if f"{BASE}_baseline_rmse" not in metrics or not new_kinds:
        return False, ["no retrain scores: the gate compares a retrained release with the production one"]
    for fd in [BASE] + new_kinds:
        new, old = metrics[f"{fd}_test_rmse"], metrics[f"{fd}_baseline_rmse"]
        if fd == BASE:
            good = new - old <= max_regression
            rule = f"new - production = {new - old:+.2f} <= {max_regression}"
        else:
            good = old - new > min_gain
            rule = f"production - new = {old - new:+.2f} > {min_gain}"
        ok &= good
        lines.append(f"{'PASS' if good else 'FAIL'}  {fd}: RMSE {old:.2f} -> {new:.2f} ({rule})")
    return ok, lines


def main():
    import mlflow
    from mlflow import MlflowClient

    from mlops import lifecycle as L
    from mlops.check_production import check_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--max-regression", type=float, default=float(os.environ.get("GATE_MAX_REGRESSION", 0.5)))
    ap.add_argument("--min-gain", type=float, default=float(os.environ.get("GATE_MIN_GAIN", 0.5)))
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    mv = client.get_model_version(L.MODEL_NAME, str(a.version))
    metrics = client.get_run(mv.run_id).data.metrics
    print(f"Gate for {L.MODEL_NAME} v{a.version} ({mv.tags.get('semver')}, trained on {mv.tags.get('trained_on')})")
    passed, lines = evaluate(metrics, a.max_regression, a.min_gain)
    for line in lines:
        print("  " + line)
    print("Release check:")
    checked = check_model(f"models:/{L.MODEL_NAME}/{a.version}")
    client.set_model_version_tag(L.MODEL_NAME, str(a.version), "gate", json.dumps(dict(
        passed=passed and checked, max_regression=a.max_regression, min_gain=a.min_gain, rules=lines)))

    if passed and checked:
        L.set_status(client, a.version, "ready", reason="passed the gate and the release check")
        print(f"v{a.version}: ready")
        return
    reason = "; ".join(l[6:] for l in lines if l.startswith("FAIL")) or "release check failed"
    L.set_status(client, a.version, "failed", reason=f"gate: {reason}")
    print(f"v{a.version}: failed ({reason})")
    sys.exit(1)


if __name__ == "__main__":
    main()
