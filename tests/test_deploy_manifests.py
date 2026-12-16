"""Deployment manifests: one edge service per node, all on the same release image."""
from pathlib import Path

import yaml

MANIFEST = Path(__file__).resolve().parents[1] / "deploy" / "rul-edges.yaml"
EDGES = ["edge1", "edge2", "edge3"]


def deployments():
    return [d for d in yaml.safe_load_all(MANIFEST.read_text()) if d and d["kind"] == "Deployment"]


def test_one_deployment_per_edge():
    by_name = {d["metadata"]["name"]: d for d in deployments()}
    assert sorted(by_name) == ["rul-edge1", "rul-edge2", "rul-edge3"]
    for edge in EDGES:
        spec = by_name[f"rul-{edge}"]["spec"]["template"]["spec"]
        assert spec["nodeSelector"] == {"kubernetes.io/hostname": edge}


def test_edges_share_image_and_layout():
    images = set()
    for d in deployments():
        spec = d["spec"]
        pod = spec["template"]["spec"]
        container = pod["containers"][0]
        assert spec["strategy"]["type"] == "Recreate"
        assert pod["hostNetwork"] is True
        assert container["name"] == "rul-edge"
        assert container["ports"][0]["containerPort"] == 8000
        images.add(container["image"])
    assert len(images) == 1
    assert images.pop().startswith("192.168.64.1:5002/rul-edge:")
