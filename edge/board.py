"""The board Prometheus reads: the latest prediction for every engine.

The service opens it at http://<edge>:8000/metrics. Prometheus visits that page every 15 seconds;
nothing is sent to Prometheus, it comes and reads.
"""
from prometheus_client import Counter, Gauge, start_http_server

FLIGHTS_LEFT = Gauge("rul_flights_left", "Latest predicted flights left (RUL) for each engine", ["engine"])
MESSAGES = Counter("edge_messages", "Sensor messages received by this edge")  # shown as edge_messages_total


def open_board(port=8000):
    start_http_server(port)


def write(engine_id, flights_left):
    FLIGHTS_LEFT.labels(engine=str(engine_id)).set(round(flights_left, 1))
    MESSAGES.inc()
