"""The edge service: sensor messages in, predictions out.

    python3 -m edge.service --edge edge3                     # on the Mac, for testing
    python3 -m edge.service --edge edge3 --broker 192.168.64.1 --model /model   # in the Docker image

Each edge serves its own group of engines: it listens only on engines/<its name>/#.
For every message there (topic engines/<edge>/<engine_id>):
  1. write it on the engine's page in the notebook
  2. give the page to the model: how many flights are left?
  3. write the answer on the board (http://<this machine>:8000/metrics) for Prometheus
"""
import argparse
import json
import os
from pathlib import Path

import mlflow
import paho.mqtt.client as mqtt

from edge import board
from edge.notebook import Notebook
from edge.predictor import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", default=os.environ.get("EDGE_NAME", "edge1"), help="which group of engines to serve")
    ap.add_argument("--broker", default=os.environ.get("MQTT_BROKER", "localhost"), help="where the MQTT broker runs")
    ap.add_argument("--model", default=os.environ.get("MODEL_URI", "models:/rul-lightgbm@production"))
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    ap.add_argument("--board-port", type=int, default=8000)
    a = ap.parse_args()
    topic = f"engines/{a.edge}/#"

    mlflow.set_tracking_uri(a.tracking_uri)  # only used when --model is a models:/ address
    notebook, predictor = Notebook(), Predictor(a.model)
    version_file = Path(a.model) / "VERSION"  # written by edge.fetch_model; absent for models:/ addresses
    version = int(version_file.read_text()) if version_file.exists() else None
    board.open_board(a.board_port, version)
    print(f"{a.edge}: model v{version or '?'} loaded from {a.model}; board open on port {a.board_port}", flush=True)

    def on_connect(client, userdata, flags, reason_code, properties):
        print(f"Connected to the broker at {a.broker}; listening on {topic}", flush=True)
        client.subscribe(topic)  # here, so it subscribes again after a reconnect

    def on_message(client, userdata, msg):
        try:
            message = json.loads(msg.payload)
            left = predictor.predict(notebook.add(message))
        except Exception as e:  # one bad message must not stop the service
            print(f"skipped a message on {msg.topic}: {type(e).__name__}: {e}", flush=True)
            return
        board.write(message["engine_id"], left)
        print(f"engine {message['engine_id']}, flight {message['flight']}: {left:.1f} flights left", flush=True)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(a.broker, 1883)
    client.loop_forever()  # reconnects by itself if the broker restarts


if __name__ == "__main__":
    main()
