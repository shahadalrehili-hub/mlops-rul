"""Replay Abeer's sample messages through the notebook and the model, and print one engine's predictions.

    python3 -m edge.replay_sample                 # engine 1, release fetched into build/edge-model
    python3 -m edge.replay_sample --engine 5
    python3 -m edge.replay_sample --board         # also write every prediction on the board, then
                                                  # keep it open at http://localhost:8000/metrics
"""
import argparse
import json
import os
import time
from pathlib import Path

import mlflow

from edge import board
from edge.notebook import Notebook
from edge.predictor import Predictor

SAMPLE = Path(__file__).resolve().parents[1] / "results" / "03_drift" / "stream_messages_sample.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", type=int, default=1)
    ap.add_argument("--model", default="build/edge-model", help="folder from edge.fetch_model, or a models:/ address")
    ap.add_argument("--board", action="store_true", help="open the board on port 8000 and keep it open")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    notebook, predictor = Notebook(), Predictor(a.model)
    if a.board:
        board.open_board(8000)
    for line in SAMPLE.read_text().splitlines():
        message = json.loads(line)
        page = notebook.add(message)
        if a.board or message["engine_id"] == a.engine:
            left = predictor.predict(page)
            if a.board:
                board.write(message["engine_id"], left)
            if message["engine_id"] == a.engine:
                print(f"engine {a.engine}, flight {message['flight']}: page has {len(page)} flights -> {left:.1f} flights left")

    if a.board:
        print("Board open at http://localhost:8000/metrics  (Ctrl+C to stop)")
        while True:
            time.sleep(1)


if __name__ == "__main__":
    main()
