"""Unit tests: sensor messages become the table the model pipeline expects."""
import json

import pytest

from mlops.messages import messages_to_frame
from p7 import config as C


def test_valid_message_becomes_a_table_row(sample_lines):
    df = messages_to_frame(sample_lines[:1])

    assert len(df) == 1
    for column in ["unit", "cycle"] + C.SETTINGS + C.SENSORS:
        assert column in df.columns


def test_rows_are_sorted_by_engine_and_flight(sample_lines):
    df = messages_to_frame(list(reversed(sample_lines[:50])))

    assert df[["unit", "cycle"]].equals(df[["unit", "cycle"]].sort_values(["unit", "cycle"]).reset_index(drop=True))


def test_message_missing_a_sensor_is_rejected(sample_lines):
    message = json.loads(sample_lines[0])
    del message["sensors"]["s4_T50"]

    with pytest.raises(ValueError, match="s4"):
        messages_to_frame([message])
