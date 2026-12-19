import argparse
import json
import os
import time

import pandas as pd
import paho.mqtt.client as mqtt

from edge.publish_sample import edge_for
from p7 import config as C, stream as S


def message(row, engine_id, step):
    return dict(time_step=step, engine_id=engine_id, flight=int(row.cycle),
                settings={k: float(getattr(row, k)) for k in C.SETTINGS},
                sensors={f"{k}_{C.SYM[k]}": float(getattr(row, k)) for k in C.SENSORS})


def build_stream(data_dir, scenario, seed):
    pools = {fd: S.engine_pool(data_dir, fd, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    sd = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    return S.build(scenario, pools, seed, sd)


def end_of_life(readings):
    live = readings[readings.step >= 0]
    g = live.assign(end=live.cycle + live.rul).groupby("engine").agg(end=("end", "first"), at=("label_step", "first"))
    due = {}
    for engine, r in g.iterrows():
        due.setdefault(int(r["at"]), []).append((int(engine), int(r["end"])))
    return due


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", os.path.expanduser("~/mlops-data/raw")))
    ap.add_argument("--scenario", default="none", choices=S.SCENARIOS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rate", type=float, default=1.0, help="time steps per second (20 readings each)")
    ap.add_argument("--history-rate", type=float, default=100.0, help="earlier flights sent per second at start")
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--once", action="store_true", help="stop at the end of the stream instead of starting a new one")
    a = ap.parse_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="fleet-simulator")
    client.connect(a.broker, 1883)
    client.loop_start()

    def send(row, step, id_offset):
        engine_id = id_offset + int(row.engine)
        client.publish(f"engines/{edge_for(engine_id)}/{engine_id}", json.dumps(message(row, engine_id, step)), qos=1)

    run = int(time.time()) % 100000
    seed, id_offset, step_offset = a.seed, run * 1000, 0
    print(f"run {run}: engine ids start at {id_offset + 1}", flush=True)
    client.publish("fleet/run", json.dumps(dict(run=run, scenario=a.scenario, seed=a.seed)), qos=1, retain=True)
    while True:
        readings, t0 = build_stream(a.data, a.scenario, seed)
        steps = int(readings.step.max()) + 1
        print(f"stream {seed}: scenario {a.scenario}, {steps} time steps; scenario engines join from step {t0}",
              flush=True)
        history = readings[readings.step < 0]
        for row in history.itertuples(index=False):
            send(row, -1, id_offset)
            time.sleep(1.0 / a.history_rate)
        print(f"sent the earlier flights of the engines already flying ({len(history)} readings)", flush=True)

        due = end_of_life(readings)
        for step, group in readings[readings.step >= 0].groupby("step", sort=True):
            start = time.monotonic()
            for row in group.itertuples(index=False):
                send(row, step_offset + int(step), id_offset)
            for engine, end in due.get(int(step), []):
                label = dict(engine_id=id_offset + engine, failed_after_flight=end, time_step=step_offset + int(step))
                client.publish(f"labels/{id_offset + engine}", json.dumps(label), qos=1)
            if step % 50 == 0:
                print(f"step {step}/{steps}: {len(group)} engines reporting", flush=True)
            time.sleep(max(0.0, 1.0 / a.rate - (time.monotonic() - start)))
        if a.once:
            break
        seed, id_offset, step_offset = seed + 1, id_offset + int(readings.engine.max()), step_offset + steps

    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
