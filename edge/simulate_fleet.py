"""Simulated fleet: 20 engines flying, each reporting to its edge after every flight.

Engines and scenarios come from Abeer's stream builder (p7.stream): FD001 engines first,
then the scenario's engines (none = more FD001; conditions = FD002; fault_mode = FD003; ...).
Each time step every flying engine sends one reading to engines/<edge>/<engine_id>.
Ground truth (remaining life, fault, scenario) is never sent: the edges only see readings.

    python -m edge.simulate_fleet                              # scenario none, 1 step per second, forever
    python -m edge.simulate_fleet --scenario conditions --rate 5
"""
import argparse
import json
import os
import time

import pandas as pd
import paho.mqtt.client as mqtt

from edge.publish_sample import edge_for
from p7 import config as C, stream as S


def message(row, engine_id):
    """One reading, in the same format as the sample messages."""
    return dict(time_step=int(row.step), engine_id=engine_id, flight=int(row.cycle),
                settings={k: float(getattr(row, k)) for k in C.SETTINGS},
                sensors={f"{k}_{C.SYM[k]}": float(getattr(row, k)) for k in C.SENSORS})


def build_stream(data_dir, scenario, seed):
    """Readings in flight order (time step, then engine), and the step where the scenario's engines start."""
    pools = {fd: S.engine_pool(data_dir, fd, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    sd = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    df, t0 = S.build(scenario, pools, seed, sd)
    return df[df.step >= 0], t0  # engines join mid-life: their earlier flights are not replayed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", os.path.expanduser("~/mlops-data/raw")))
    ap.add_argument("--scenario", default="none", choices=S.SCENARIOS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rate", type=float, default=1.0, help="time steps per second (20 readings each)")
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--once", action="store_true", help="stop at the end of the stream instead of starting a new one")
    a = ap.parse_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="fleet-simulator")
    client.connect(a.broker, 1883)
    client.loop_start()

    seed, id_offset = a.seed, 0  # a new stream continues with new engine ids
    while True:
        readings, t0 = build_stream(a.data, a.scenario, seed)
        steps = int(readings.step.max()) + 1
        print(f"stream {seed}: scenario {a.scenario}, {steps} time steps; scenario engines join from step {t0}",
              flush=True)
        for step, group in readings.groupby("step", sort=True):
            start = time.monotonic()
            for row in group.itertuples(index=False):
                engine_id = id_offset + int(row.engine)
                client.publish(f"engines/{edge_for(engine_id)}/{engine_id}", json.dumps(message(row, engine_id)), qos=1)
            if step % 50 == 0:
                print(f"step {step}/{steps}: {len(group)} engines reporting", flush=True)
            time.sleep(max(0.0, 1.0 / a.rate - (time.monotonic() - start)))
        if a.once:
            break
        seed, id_offset = seed + 1, id_offset + int(readings.engine.max())

    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
