import json
import numpy as np
import pandas as pd
from . import config as C, data as D

SCENARIOS = ["none", "conditions", "fault_mode", "conditions_fault", "sensor_drift", "sensor_stuck", "sensor_spikes",
             "sensor_multi"]
MULTI = (4, 5)
MULTI_ENGINES = 5


def engine_pool(data_dir, fd, tag):
    tr, te, rul = D.load(data_dir, fd)
    _, te = D.add_rul(tr, te, rul)
    out = []
    for i, (u, e) in enumerate(te.groupby("unit")):
        out.append(dict(src=fd, unit=int(u), rows=e.reset_index(drop=True), rul_last=int(rul[i]), fault=None, tag=tag))
    return out


def onset_of(n, rng):
    lo = min(30, n // 2)
    hi = max(lo, n - 40)
    return int(rng.integers(lo, hi + 1))


def fault(x, kind, onset, sd, rng):
    x = x.copy()
    n = len(x)
    t = np.arange(n) - onset
    on = t >= 0
    if kind in ("sensor_drift", "drift"):
        x = x + on * np.minimum(np.maximum(t, 0) / 100, 1) * 3 * sd
    elif kind in ("sensor_stuck", "stuck"):
        x = np.where(on, x[onset], x)
    elif kind in ("sensor_spikes", "spikes"):
        x = x + on * (rng.random(n) < 0.05) * 6 * sd
    return x


def inject(engine, kind, sd, rng, sensor=C.FAULT_SENSOR):
    e = dict(engine)
    r = e["rows"].copy()
    onset = onset_of(len(r), rng)
    r[sensor] = fault(r[sensor].to_numpy(dtype=float), kind, onset, sd, rng)
    e["rows"] = r
    e["fault"] = kind
    e["onset"] = onset
    return e


def inject_multi(engine, sds, rng):
    e = dict(engine)
    r = e["rows"].copy()
    onset = onset_of(len(r), rng)
    bad = rng.choice(list(sds.index), rng.integers(MULTI[0], MULTI[1] + 1), replace=False)
    for s in bad:
        r[s] = fault(r[s].to_numpy(dtype=float), rng.choice(["drift", "stuck", "spikes"]), onset, sds[s], rng)
    e["rows"] = r
    e["fault"] = "sensor_multi"
    e["onset"] = onset
    e["bad"] = ",".join(sorted(bad))
    return e


def monitored_sd(pools):
    rows = pd.concat([e["rows"] for e in pools["FD001"]])
    keep = D.select_sensors(rows, np.zeros(len(rows), dtype=int))
    return rows[keep].std()


def halves(pools):
    out = {"A": {}, "B": {}}
    for fd, pool in pools.items():
        units = sorted(e["unit"] for e in pool)
        first = set(units[:len(units) // 2])
        out["A"][fd] = [e for e in pool if e["unit"] in first]
        out["B"][fd] = [e for e in pool if e["unit"] not in first]
    return out


def draw(pool, n, rng):
    idx = np.concatenate([rng.permutation(len(pool)) for _ in range(-(-n // len(pool)))])[:n]
    return [pool[i] for i in idx]


def build(scenario, pools, seed, sd_fault, sensor=C.FAULT_SENSOR):
    rng = np.random.default_rng(seed)
    a = draw(pools["FD001"], C.N_BEFORE, rng)
    if scenario == "conditions":
        b = draw(pools["FD002"], C.N_AFTER, rng)
    elif scenario == "fault_mode":
        b = draw(pools["FD003"], C.N_AFTER, rng)
    elif scenario == "conditions_fault":
        b = draw(pools["FD004"], C.N_AFTER, rng)
    else:
        b = draw(pools["FD001"], C.N_AFTER, rng)
        if scenario == "sensor_multi":
            sds = monitored_sd(pools)
            bad = set(rng.choice(len(b), MULTI_ENGINES, replace=False).tolist())
            b = [inject_multi(e, sds, rng) if i in bad else e for i, e in enumerate(b)]
        elif scenario.startswith("sensor"):
            b = [inject(e, scenario, sd_fault, rng, sensor) for e in b]
    queue = [(e, False) for e in a] + [(e, True) for e in b]
    return _simulate(queue, rng)


def _simulate(queue, rng):
    slots, rows, t0, step, uid = [None] * C.FLEET_SIZE, [], None, 0, 0
    qi = 0
    while True:
        for k in range(C.FLEET_SIZE):
            if slots[k] is None and qi < len(queue):
                e, after = queue[qi]
                qi += 1
                uid += 1
                if after and t0 is None:
                    t0 = step
                start = int(rng.integers(0, len(e["rows"]))) if step == 0 else 0
                for j in range(start):
                    r = e["rows"].iloc[j]
                    rec = {c: r[c] for c in C.SETTINGS + C.SENSORS}
                    rec.update(step=-1, slot=k, engine=uid, source=e["src"], src_unit=e["unit"], cycle=int(r.cycle),
                               rul=float(r.RUL), after=after, fault=e["fault"] or "", onset=e.get("onset", -1), bad=e.get("bad", ""), label_step=-1)
                    rows.append(rec)
                slots[k] = dict(e=e, after=after, i=start, uid=uid)
        if all(s is None for s in slots):
            break
        for k, s in enumerate(slots):
            if s is None:
                continue
            e, i = s["e"], s["i"]
            r = e["rows"].iloc[i]
            n = len(e["rows"])
            rec = {c: r[c] for c in C.SETTINGS + C.SENSORS}
            rec.update(step=step, slot=k, engine=s["uid"], source=e["src"], src_unit=e["unit"], cycle=int(r.cycle),
                       rul=float(r.RUL), after=s["after"], fault=e["fault"] or "", onset=e.get("onset", -1), bad=e.get("bad", ""),
                       label_step=step + (n - 1 - i) + e["rul_last"])
            rows.append(rec)
            s["i"] += 1
            if s["i"] >= n:
                slots[k] = None
        step += 1
    df = pd.DataFrame(rows)
    return df.sort_values(["step", "slot"]).reset_index(drop=True), t0


def to_messages(df, path, n=300):
    with open(path, "w") as f:
        for _, r in df.head(n).iterrows():
            msg = dict(time_step=int(r.step), engine_id=int(r.engine), flight=int(r.cycle),
                       settings={k: float(r[k]) for k in C.SETTINGS},
                       sensors={f"{k}_{C.SYM[k]}": float(r[k]) for k in C.SENSORS})
            f.write(json.dumps(msg) + "\n")