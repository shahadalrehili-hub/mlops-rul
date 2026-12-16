"""The edge's metrics board, read by Prometheus at http://<edge>:8000/metrics.

Prometheus pulls this page every 15 seconds. Besides the latest prediction per engine, it shows
whether the service is healthy right now: MQTT connection, messages, predictions, errors,
prediction latency and the time of the last message, plus the release it serves.
"""
import time

from prometheus_client import Counter, Gauge, Histogram, start_http_server

FLIGHTS_LEFT = Gauge("rul_flights_left", "Latest predicted flights left (RUL) for each engine", ["engine"])
MESSAGES = Counter("edge_messages", "Sensor messages received")
PREDICTIONS = Counter("edge_predictions", "Messages that produced a valid prediction")
ERRORS = Counter("edge_errors", "Messages that could not be processed")
TELEMETRY = Counter("edge_telemetry_published", "Telemetry messages published to the fleet monitor")
LATENCY = Histogram("edge_prediction_seconds", "Time to predict one message",
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5))
LAST_MESSAGE = Gauge("edge_last_message_timestamp_seconds", "Unix time of the last message received")
MQTT_CONNECTED = Gauge("edge_mqtt_connected", "1 while connected to the MQTT broker")
MODEL_VERSION = Gauge("edge_model_version", "MLflow version of the rul-release this edge serves")
RELEASE = Gauge("edge_release_info", "Release served by this edge (value is always 1)", ["version", "semver"])


def open_board(port=8000, version=None, semver=None):
    if version is not None:
        MODEL_VERSION.set(version)
        RELEASE.labels(version=str(version), semver=semver or "unknown").set(1)
    start_http_server(port)


def record_message():
    MESSAGES.inc()
    LAST_MESSAGE.set(time.time())


def record_prediction(engine_id, flights_left, seconds):
    FLIGHTS_LEFT.labels(engine=str(engine_id)).set(round(flights_left, 1))
    PREDICTIONS.inc()
    LATENCY.observe(seconds)


def record_error():
    ERRORS.inc()


def record_telemetry():
    TELEMETRY.inc()


def set_connected(connected):
    MQTT_CONNECTED.set(1 if connected else 0)


def write(engine_id, flights_left):
    """Message and prediction in one call (used by edge.replay_sample)."""
    record_message()
    record_prediction(engine_id, flights_left, 0.0)
