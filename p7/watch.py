import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
from p7 import config as C, stream as S, models as M, monitor_store as MS, closed_loop as CL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--monitor", default="monitor_v1")
    ap.add_argument("--scenario", default="none", choices=S.SCENARIOS)
    ap.add_argument("--new", default=None, help="FD002, FD003 or FD004: mixed fleet after RETRAIN")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    folder = Path(a.models)
    model = M.load_deployed(folder)
    mon = MS.load(folder / a.monitor)
    pools = {fd: S.engine_pool(a.data, fd, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    sd = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    if a.new:
        df, t0 = CL.mixed_fleet(a.new, a.scenario, pools, a.seed, sd)
    else:
        df, t0 = S.build(a.scenario, pools, a.seed, sd)
    st = CL.prepare(df, t0, a.seed, model, mon["pipe"])
    for e in MS.decide(mon, st):
        print(json.dumps(e))


if __name__ == "__main__":
    main()
