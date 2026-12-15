"""Release checks: the release folder is complete, loads, and predicts valid values."""
import json

import numpy as np

from mlops.messages import messages_to_frame
from p7 import models as M, monitor_store as MS
from tests.conftest import RELEASE

REQUIRED = ["deployed.json", "pipeline_FD001.joblib", "monitor_v1.joblib", "monitor_v1.json"]


def test_release_folder_is_complete():
    for name in REQUIRED:
        assert (RELEASE / name).exists(), f"missing {name}"
    info = json.loads((RELEASE / "deployed.json").read_text())
    assert (RELEASE / info["file"]).exists(), f"missing model file {info['file']}"


def test_model_predicts_finite_non_negative_values(sample_lines):
    model = M.load_deployed(RELEASE)
    df = messages_to_frame(sample_lines)
    predictions = model.predict_df(df)

    assert len(predictions) == len(df)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_monitor_matches_its_card():
    monitor = MS.load(RELEASE / "monitor_v1")
    card = json.loads((RELEASE / "monitor_v1.json").read_text())

    assert list(monitor["pipe"].sensors) == card["sensors"]
    assert int(monitor["decider"].R) == card["R"]
