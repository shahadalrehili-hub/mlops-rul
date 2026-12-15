import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from p7 import config as C, stream as S, drift as DR, decision as DE, models as M, monitor_store as MS

def _data_arg():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    return ap.parse_known_args()[0].data


_given = _data_arg()
_candidates = [Path(_given)] if _given else [ROOT / "data" / "raw", ROOT / "CMAPSSData", ROOT / "data",
                                              ROOT.parent / "CMAPSSData", ROOT.parent / "data"]
DATA = next((p for p in _candidates if (p / "train_FD001.txt").exists()), None)
MODELS = ROOT / "results" / "02_models" / "models"
SAVED = ROOT / "results" / "03_drift"
OUT = ROOT / "results" / "08_phase2"
CACHE = OUT / "cache"
CONFIG = Path(__file__).resolve().parent / "phase2_config.json"

if not CONFIG.exists():
    raise SystemExit(f"missing {CONFIG}")


def config_hash():
    import hashlib
    return hashlib.sha256(CONFIG.read_bytes()).hexdigest()


class Timer:
    def __init__(self):
        self.t = {}

    def add(self, key, secs):
        self.t[key] = self.t.get(key, 0.0) + secs

    def run(self, key, fn, *a, **k):
        s = time.perf_counter()
        r = fn(*a, **k)
        self.add(key, time.perf_counter() - s)
        return r


def load_reference():
    if DATA is None:
        raise SystemExit("train_FD001.txt not found in: " + "; ".join(str(p) for p in _candidates)
                         + '\nrun with --data "full path of the folder that holds train_FD001.txt"')
    model = M.load_deployed(MODELS)
    mon = MS.load(MODELS / "monitor_v1")
    pools = {fd: S.engine_pool(DATA, fd, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    halves = S.halves(pools)
    sd_fault = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    return dict(model=model, mon=mon, pools=pools, halves=halves, sd_fault=sd_fault, sds=S.monitored_sd(pools))


def fold_name(cal_h, eval_h):
    return f"calibrate on {cal_h}, test on {eval_h}"


def fold_setup(ref, cal_h, eval_h, timer=None):
    timer = timer or Timer()
    mon = ref["mon"]
    cal_p = DR.cal_pools(ref["halves"][cal_h], ref["pools"])
    eval_p = DR.cal_pools(ref["halves"][eval_h], ref["pools"])
    cal = [timer.run("stream", DR.make_stream, "none", s, cal_p, ref["model"], mon["pipe"], ref["sd_fault"])
           for s in DR.CAL_SEEDS]
    p_cal = timer.run("calibrate", DR.calibrate, cal, mon["thr"], mon["ref"], mon["twin"], mon["res_ref"])
    dec = copy.copy(mon["decider"])
    timer.run("calibrate_R", dec.calibrate_R, cal)
    return dict(fold=fold_name(cal_h, eval_h), cal_h=cal_h, eval_h=eval_h, cal=cal, p_cal=p_cal, dec=dec,
                eval_p=eval_p, cal_p=cal_p)


def engine_table(st):
    df = st["df"]
    bad = df["bad"] if "bad" in df else pd.Series("", index=df.index)
    g = df.assign(bad=bad).groupby("unit").agg(
        source=("source", "first"), src_unit=("src_unit", "first"), after=("after", "first"),
        fault=("fault", "first"), onset=("onset", "first"), bad=("bad", "first"),
        entry_step=("step", "min"), exit_step=("step", "max"), flights=("step", "size"),
        entry_cycle=("cycle", "min"), exit_cycle=("cycle", "max"))
    sensor = st.get("fault_sensor", C.FAULT_SENSOR)
    faulty = []
    for u, r in g.iterrows():
        if not r.after or r.fault == "":
            faulty.append("")
        elif r.bad:
            faulty.append(r.bad)
        else:
            faulty.append(sensor)
    g["faulty_sensors"] = faulty
    g["onset_step"] = np.where(g.onset >= 0, g.entry_step + g.onset.clip(lower=0), -1)
    g["source_id"] = g.source + ":" + g.src_unit.astype(str)
    return g.reset_index()


def save_stream(path, st, F, res, alarms, events, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = st["df"]
    rows = pd.DataFrame(dict(row=np.arange(len(df)), unit=df.unit.to_numpy(), step=df.step.to_numpy(),
                             cycle=df.cycle.to_numpy(), source=df.source.to_numpy(), src_unit=df.src_unit.to_numpy(),
                             after=df.after.to_numpy(), err=st["err"]))
    np.savez_compressed(path.with_suffix(".npz"), F=F.astype(bool), res=res.astype(np.float32))
    rows.to_csv(path.with_suffix(".rows.csv.gz"), index=False)
    engine_table(st).to_csv(path.with_suffix(".engines.csv"), index=False)
    al = {f"{k[0]}|{k[1]}": [int(t) for t in v] for k, v in alarms.items()}
    path.with_suffix(".json").write_text(json.dumps(dict(meta, t0=int(st["t0"]), alarms=al, events=events), default=_js),
                                         encoding="utf-8")


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def load_stream(path):
    z = np.load(path.with_suffix(".npz"))
    rows = pd.read_csv(path.with_suffix(".rows.csv.gz"))
    eng = pd.read_csv(path.with_suffix(".engines.csv"), keep_default_na=False)
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    alarms = {tuple(k.split("|")): v for k, v in info.pop("alarms").items()}
    return dict(F=z["F"], res=z["res"], rows=rows, engines=eng, alarms=alarms, **info)
