"""Simulated data collection: the test files replayed as a fleet of engines in service.

FLEET_SIZE engines fly at the same time; every time step each one sends one message (one flight).
When an engine's recorded history ends it leaves the fleet and the next engine from the pool joins,
so the fleet keeps a realistic mix of young and old engines and the stream is ordered in time.

Label delay: the true remaining life of an engine's flights is only known when it fails, i.e.
RUL_last steps after its last message (RUL_last from the RUL file).

Scenarios (the change starts when the first engine of the second pool joins, at step t0):
  none            FD001 engines, then FD001 engines again in a new order (no change)
  conditions      FD001 engines, then FD002 engines (6 operating conditions)    -> data drift
  fault_mode      FD001 engines, then FD003 engines (fan wear added)            -> concept drift
  conditions_fault FD001 engines, then FD004 engines (6 conditions AND fan wear) -> both at once (test only)
  sensor_drift    FD001 engines, then FD001 engines whose T50 sensor drifts (bias grows to 3 sd over 100 flights)
  sensor_stuck    ... whose T50 sensor freezes at its first value
  sensor_spikes   ... whose T50 sensor has +6 sd spikes on 5% of flights
"""
import json
import numpy as np
import pandas as pd
from . import config as C, data as D

SCENARIOS = ["none", "conditions", "fault_mode", "conditions_fault", "sensor_drift", "sensor_stuck", "sensor_spikes"]


def engine_pool(data_dir, fd, tag):
    tr, te, rul = D.load(data_dir, fd)
    _, te = D.add_rul(tr, te, rul)
    out = []
    for i, (u, e) in enumerate(te.groupby("unit")):
        out.append(dict(src=fd, unit=int(u), rows=e.reset_index(drop=True), rul_last=int(rul[i]), fault=None, tag=tag))
    return out


def inject(engine, kind, sd, rng):
    e = dict(engine); r = e["rows"].copy(); x = r[C.FAULT_SENSOR].to_numpy(dtype=float); n = len(x)
    if kind == "sensor_drift":
        x = x + np.minimum(np.arange(n) / 100, 1) * 3 * sd
    elif kind == "sensor_stuck":
        x = np.full(n, x[0])
    elif kind == "sensor_spikes":
        x = x + (rng.random(n) < 0.05) * 6 * sd
    r[C.FAULT_SENSOR] = x; e["rows"] = r; e["fault"] = kind
    return e


def build(scenario, pools, seed, sd_fault):
    rng = np.random.default_rng(seed)
    a = [pools["FD001"][i] for i in rng.permutation(len(pools["FD001"]))][:C.N_BEFORE]
    if scenario == "conditions":
        b = [pools["FD002"][i] for i in rng.permutation(len(pools["FD002"]))][:C.N_AFTER]
    elif scenario == "fault_mode":
        b = [pools["FD003"][i] for i in rng.permutation(len(pools["FD003"]))][:C.N_AFTER]
    elif scenario == "conditions_fault":
        b = [pools["FD004"][i] for i in rng.permutation(len(pools["FD004"]))][:C.N_AFTER]
    else:
        b = [pools["FD001"][i] for i in rng.permutation(len(pools["FD001"]))][:C.N_AFTER]
        if scenario.startswith("sensor"):
            b = [inject(e, scenario, sd_fault, rng) for e in b]
    queue = [(e, False) for e in a] + [(e, True) for e in b]
    return _simulate(queue, rng)


def _simulate(queue, rng):
    """Fill FLEET_SIZE slots; each step every active engine emits its next flight.
    The first engines join part-way through their history (random age), so the fleet starts with a
    mix of young and old engines instead of all new ones; their earlier flights are kept as history
    for the windows but are not sent (marked warmup)."""
    slots, rows, t0, step, uid = [None] * C.FLEET_SIZE, [], None, 0, 0
    qi = 0
    while True:
        for k in range(C.FLEET_SIZE):
            if slots[k] is None and qi < len(queue):
                e, after = queue[qi]; qi += 1; uid += 1
                if after and t0 is None:
                    t0 = step
                start = int(rng.integers(0, len(e["rows"]))) if step == 0 else 0
                for j in range(start):   # history before monitoring started
                    r = e["rows"].iloc[j]
                    rec = {c: r[c] for c in C.SETTINGS + C.SENSORS}
                    rec.update(step=-1, slot=k, engine=uid, source=e["src"], src_unit=e["unit"], cycle=int(r.cycle),
                               rul=float(r.RUL), after=after, fault=e["fault"] or "", label_step=-1)
                    rows.append(rec)
                slots[k] = dict(e=e, after=after, i=start, uid=uid)
        if all(s is None for s in slots):
            break
        for k, s in enumerate(slots):
            if s is None:
                continue
            e, i = s["e"], s["i"]; r = e["rows"].iloc[i]; n = len(e["rows"])
            rec = {c: r[c] for c in C.SETTINGS + C.SENSORS}
            rec.update(step=step, slot=k, engine=s["uid"], source=e["src"], src_unit=e["unit"], cycle=int(r.cycle),
                       rul=float(r.RUL), after=s["after"], fault=e["fault"] or "",
                       label_step=step + (n - 1 - i) + e["rul_last"])   # known when the engine fails
            rows.append(rec)
            s["i"] += 1
            if s["i"] >= n:
                slots[k] = None
        step += 1
    df = pd.DataFrame(rows)
    return df.sort_values(["step", "slot"]).reset_index(drop=True), t0


def to_messages(df, path, n=300):
    """What the sensors send: one JSON message per engine per flight (the network layer payload)."""
    with open(path, "w") as f:
        for _, r in df.head(n).iterrows():
            msg = dict(time_step=int(r.step), engine_id=int(r.engine), flight=int(r.cycle),
                       settings={k: float(r[k]) for k in C.SETTINGS},
                       sensors={f"{k}_{C.SYM[k]}": float(r[k]) for k in C.SENSORS})
            f.write(json.dumps(msg) + "\n")