"""Shared fixtures for the test suite."""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "results" / "02_models" / "models"
SAMPLE = ROOT / "results" / "03_drift" / "stream_messages_sample.jsonl"


@pytest.fixture(scope="session")
def sample_lines():
    return SAMPLE.read_text().splitlines()


@pytest.fixture(scope="session")
def data_dir():
    path = os.environ.get("DATA_DIR")
    if not path or not (Path(path) / "train_FD001.txt").exists():
        pytest.skip("C-MAPSS data not found; set DATA_DIR")
    return path
