import argparse
import json
import math
import os
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from edge import board
from edge.notebook import Notebook
from edge.predictor import Predictor

READING_FIELDS = ("time_step", "engine_id", "flight", "settings", "sensors")


def release_of(model_dir):
    folder = Path(model_dir)
    version = folder / "VERSION"
    semver = folder / "SEMVER"
    return (int(version.read_text()) if version.exists() else None,
            semver.read_text().strip() if semver.exists() else None)


def make_telemetry(edge, message, flights_left, version, semver):
    out = {k: message[k] for k in READING_FIELDS if k in message}
    out.update(edge=edge, predicted_rul=round(float(flights_left), 2),
               model_version=version, semver=semver, published_at=round(time.time(), 3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", default=os.environ.get("EDGE_NAME", "edge1"), help="which group of engines to serve")
    ap.add_argument("--broker", default=os.environ.get("MQTT_BROKER", "localhost"))
    ap.add_argument("--model", default=os.environ.get("MODEL_DIR", "/model"), help="folder from edge.fetch_model")
    ap.add_argument("--board-port", type=int, default=8000)
    a = ap.parse_args()
    topic = f"engines/{a.edge}/#"

    notebook, predictor = Notebook(), Predictor(a.model)
    version, semver = release_of(a.model)
    board.open_board(a.board_port, version, semver)
    print(f"{a.edge}: release v{version} ({semver}) loaded from {a.model}; board on port {a.board_port}", flush=True)

    def on_connect(client, userdata, flags, reason_code, properties):
        board.set_connected(True)
        client.subscribe(topic, qos=1)
        print(f"Connected to the broker at {a.broker}; listening on {topic}", flush=True)

    def on_disconnect(client, userdata, flags, reason_code, properties):
        board.set_connected(False)
        print(f"Disconnected from the broker ({reason_code}); reconnecting", flush=True)

    def on_message(client, userdata, msg):
        board.record_message()
        try:
            message = json.loads(msg.payload)
            start = time.perf_counter()
            left = predictor.predict(notebook.add(message))
            seconds = time.perf_counter() - start
            if not math.isfinite(left):
                raise ValueError(f"prediction is {left}")
        except Exception as e:
            board.record_error()
            print(f"skipped a message on {msg.topic}: {type(e).__name__}: {e}", flush=True)
            return
        board.record_prediction(message["engine_id"], left, seconds)
        telemetry = make_telemetry(a.edge, message, left, version, semver)
        client.publish(f"telemetry/{a.edge}/{message['engine_id']}", json.dumps(telemetry), qos=1)
        board.record_telemetry()
        print(f"engine {message['engine_id']}, flight {message['flight']}: {left:.1f} flights left", flush=True)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"rul-edge-{a.edge}")
    client.on_connect, client.on_disconnect, client.on_message = on_connect, on_disconnect, on_message
    board.set_connected(False)
    client.connect(a.broker, 1883)
    client.loop_forever()


if __name__ == "__main__":
    main()
