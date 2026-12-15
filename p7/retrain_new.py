import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from p7 import config as C, data as D, stream as S, models as M, monitor_store as MS, closed_loop as CL


def test_rmse(model, data, fd):
    tr, te, rul = D.load(data, fd)
    _, te = D.add_rul(tr, te, rul)
    last = (te.groupby("unit").cycle.transform("max") == te.cycle).to_numpy()
    p = model.predict_df(te)[last]
    return float(np.sqrt(np.mean((p - np.minimum(te.RUL.to_numpy()[last], C.RUL_CAP)) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--monitor", default="monitor_v1")
    ap.add_argument("--new", required=True, help="FD002, FD003 or FD004")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    folder, out = Path(a.models), Path(a.out)
    old_model = M.load_deployed(folder)
    old = MS.load(folder / a.monitor)
    tr = {fd: D.add_rul(*D.load(a.data, fd))[0] for fd in ("FD001", a.new)}
    train = CL.joined(tr["FD001"], tr[a.new])
    cls = M.TREE_MODELS[old_model.name]
    final, pipe, cv, oof = M.deploy(cls, train, C.MODEL_EMA_ALPHA, seed=0)
    model = M.OnPipeline(final, pipe, final.name)
    thr = float(np.quantile(oof, 0.75))
    mon = CL.Monitor(train, old["pipe"].sensors, k=old["decider"].rob.B.shape[1])
    pools = {fd: S.engine_pool(a.data, fd, fd) for fd in ("FD001", a.new)}
    sd = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    p = CL.calibrated(mon, a.new, pools, sd, model, thr)

    M.save_deployed(final, pipe, out)
    card = MS.save(out / "monitor_v2", mon.pipe, mon.twin, mon.res_ref, mon.ref, p, thr, mon.decider,
                   f"FD001 + {a.new} train")
    check = {fd: dict(before=round(test_rmse(old_model, a.data, fd), 2), after=round(test_rmse(model, a.data, fd), 2))
             for fd in ("FD001", a.new)}
    report = dict(model=final.name, trees=cv["n_trees"], cv_rmse=round(cv["cv_rmse_mean"], 2), test_rmse=check,
                  monitor=card)
    (out / "retrain_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test_rmse"]))


if __name__ == "__main__":
    main()
