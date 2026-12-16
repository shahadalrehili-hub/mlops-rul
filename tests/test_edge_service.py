"""Unit tests: edge telemetry and metrics board."""
from prometheus_client import REGISTRY

from edge import board
from edge.service import make_telemetry, release_of

READING = {"time_step": 4, "engine_id": 14, "flight": 112, "settings": {"op1": 0.0}, "sensors": {"s4_T50": 1400.0}}


def metric(name, labels=None):
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def test_telemetry_carries_reading_prediction_and_release():
    t = make_telemetry("edge3", READING, 64.123, 1, "1.0.0")

    assert t["edge"] == "edge3" and t["engine_id"] == 14 and t["flight"] == 112
    assert t["sensors"] == READING["sensors"] and t["settings"] == READING["settings"]
    assert t["predicted_rul"] == 64.12
    assert (t["model_version"], t["semver"]) == (1, "1.0.0")


def test_telemetry_never_forwards_simulation_ground_truth():
    t = make_telemetry("edge3", {**READING, "after": True, "fault": "sensor_drift"}, 50.0, 1, "1.0.0")

    assert "after" not in t and "fault" not in t


def test_release_is_read_from_the_model_folder(tmp_path):
    (tmp_path / "VERSION").write_text("3")
    (tmp_path / "SEMVER").write_text("1.2.0\n")

    assert release_of(tmp_path) == (3, "1.2.0")
    assert release_of(tmp_path / "missing") == (None, None)


def test_board_counts_messages_predictions_and_errors():
    before = {n: metric(n) for n in ("edge_messages_total", "edge_predictions_total", "edge_errors_total")}
    board.record_message()
    board.record_prediction(14, 64.1, 0.02)
    board.record_message()
    board.record_error()

    assert metric("edge_messages_total") - before["edge_messages_total"] == 2
    assert metric("edge_predictions_total") - before["edge_predictions_total"] == 1
    assert metric("edge_errors_total") - before["edge_errors_total"] == 1
    assert metric("rul_flights_left", {"engine": "14"}) == 64.1


def test_board_shows_the_mqtt_connection():
    board.set_connected(True)
    assert metric("edge_mqtt_connected") == 1
    board.set_connected(False)
    assert metric("edge_mqtt_connected") == 0
