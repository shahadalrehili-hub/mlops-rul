"""Send Abeer's sample messages to the MQTT broker, like engines reporting after each flight.

Each engine belongs to one edge (engines 1, 4, 7 ... -> edge1; 2, 5, 8 ... -> edge2; 3, 6, 9 ... -> edge3),
so its messages go to the topic engines/<edge>/<engine_id>.

    python3 -m edge.publish_sample                 # broker on this Mac, one message every 0.2 s
    python3 -m edge.publish_sample --delay 0.05
"""
import argparse
import json
import time
from pathlib import Path

import paho.mqtt.client as mqtt

EDGES = ["edge1", "edge2", "edge3"]
SAMPLE = Path(__file__).resolve().parents[1] / "results" / "03_drift" / "stream_messages_sample.jsonl"


def edge_for(engine_id):
    return EDGES[(engine_id - 1) % len(EDGES)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--delay", type=float, default=0.2, help="seconds between messages")
    a = ap.parse_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.connect(a.broker, 1883)
    client.loop_start()
    lines = SAMPLE.read_text().splitlines()
    for i, line in enumerate(lines, 1):
        engine = json.loads(line)["engine_id"]
        client.publish(f"engines/{edge_for(engine)}/{engine}", line, qos=1).wait_for_publish()
        if i % 50 == 0:
            print(f"sent {i}/{len(lines)} messages", flush=True)
        time.sleep(a.delay)
    client.loop_stop()
    client.disconnect()
    print("done")


if __name__ == "__main__":
    main()
