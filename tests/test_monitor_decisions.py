"""Integration tests: the release model and monitor decide correctly on simulated fleet streams."""
import json
import subprocess
import sys

import pytest

from tests.conftest import RELEASE, ROOT

pytestmark = pytest.mark.data


def decisions(data_dir, scenario):
    out = subprocess.run(
        [sys.executable, "-m", "p7.watch", "--data", data_dir, "--models", str(RELEASE), "--scenario", scenario],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [json.loads(line)["action"] for line in out.splitlines() if line.strip()]


def test_no_retrain_on_an_unchanged_fleet(data_dir):
    assert "RETRAIN" not in decisions(data_dir, "none")


def test_retrain_when_new_operating_conditions_appear(data_dir):
    assert "RETRAIN" in decisions(data_dir, "conditions")
