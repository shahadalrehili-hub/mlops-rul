import argparse
import os

MODEL_NAME = "rul-release"
MIRROR_TAG = "Release Status"

ALLOWED = {
    None: {"candidate"},
    "candidate": {"ready", "failed"},
    "ready": {"canary", "failed"},
    "canary": {"production", "failed"},
    "production": {"previous", "failed"},
    "previous": {"production", "retired"},
    "failed": set(),
    "retired": set(),
}


class LifecycleError(Exception):
    pass


def status(client, version):
    return client.get_model_version(MODEL_NAME, str(version)).tags.get("status")


def alias(client, name):
    v = client.get_registered_model(MODEL_NAME).aliases.get(name)
    return int(v) if v is not None else None


def set_status(client, version, new, reason=None, edge=None):
    current = status(client, version)
    if new not in ALLOWED.get(current, set()):
        raise LifecycleError(f"v{version}: {current} -> {new} is not allowed")
    if new == "failed" and not reason:
        raise LifecycleError(f"v{version}: a failed release needs a reason")
    client.set_model_version_tag(MODEL_NAME, str(version), "status", new)
    if reason:
        client.set_model_version_tag(MODEL_NAME, str(version), "status_reason", reason)
    if new == "failed":
        client.set_model_version_tag(MODEL_NAME, str(version), "failed_reason", reason)
        if edge:
            client.set_model_version_tag(MODEL_NAME, str(version), "failed_edge", edge)
    mirror(client, version, new)


def mirror(client, version, state):
    mv = client.get_model_version(MODEL_NAME, str(version))
    try:
        if getattr(mv, "run_id", None):
            client.set_tag(mv.run_id, MIRROR_TAG, state)
        source = getattr(mv, "source", "") or ""
        model_id = getattr(mv, "model_id", None) or (source[len("models:/"):] if source.startswith("models:/m-") else None)
        if model_id and hasattr(client, "set_logged_model_tags"):
            client.set_logged_model_tags(model_id, {MIRROR_TAG: state})
    except Exception as e:
        print(f"could not mirror the state of v{version}: {type(e).__name__}: {e}")


def promote(client, version):
    old_prod, old_prev = alias(client, "production"), alias(client, "previous")
    set_status(client, version, "production", reason="passed the canary on every edge")
    if old_prev is not None and old_prev != version:
        set_status(client, old_prev, "retired", reason=f"replaced as previous by v{old_prod}")
        client.delete_registered_model_alias(MODEL_NAME, "previous")
    if old_prod is not None and old_prod != version:
        set_status(client, old_prod, "previous", reason=f"replaced in production by v{version}")
        client.set_registered_model_alias(MODEL_NAME, "previous", str(old_prod))
    client.set_registered_model_alias(MODEL_NAME, "production", str(version))


def rollback_production(client, reason):
    prod, prev = alias(client, "production"), alias(client, "previous")
    if prev is None:
        raise LifecycleError("no previous release to roll back to")
    set_status(client, prod, "failed", reason=reason)
    set_status(client, prev, "production")
    client.set_registered_model_alias(MODEL_NAME, "production", str(prev))
    client.delete_registered_model_alias(MODEL_NAME, "previous")


def set_edge_version(client, edge, version):
    client.set_registered_model_tag(MODEL_NAME, f"{edge}_version", str(version))


def print_status(client):
    model = client.get_registered_model(MODEL_NAME)
    edges = {k: v for k, v in model.tags.items() if k.endswith("_version")}
    for v in sorted(client.search_model_versions(f"name = '{MODEL_NAME}'"), key=lambda v: int(v.version)):
        labels = [a for a, num in model.aliases.items() if num == v.version]
        print(f"  v{v.version}  {v.tags.get('semver', '-'):8} {v.tags.get('status', '-'):11} "
              f"{', '.join(labels) or '-':12} {v.tags.get('failed_reason', '')}")
    print("  edges: " + (", ".join(f"{k.replace('_version', '')}=v{v}" for k, v in sorted(edges.items())) or "-"))


def main():
    import mlflow
    from mlflow import MlflowClient

    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--version", type=int)
    ap.add_argument("--to", choices=sorted(s for s in ALLOWED if s))
    ap.add_argument("--reason")
    ap.add_argument("--sync", action="store_true", help="write 'Release Status' for every version")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    if a.version is not None and a.to:
        set_status(client, a.version, a.to, reason=a.reason)
    if a.sync:
        for v in client.search_model_versions(f"name = '{MODEL_NAME}'"):
            if v.tags.get("status"):
                mirror(client, v.version, v.tags["status"])
    print_status(client)


if __name__ == "__main__":
    main()
