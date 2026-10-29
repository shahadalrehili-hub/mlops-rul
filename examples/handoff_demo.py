"""How to use model v1 and the monitor from code (for the CI/CD part).

    python examples/handoff_demo.py --data "PATH/TO/data/raw" --results results

Three checks, each printed with the reference value from results/:
  A. load model v1 from its saved files and score the FD001 test set   (reference: model_runs.csv, LightGBM seed 0)
  B. turn JSON messages into a table and predict remaining life per message
  C. rebuild the monitor from the saved thresholds and replay two scenarios
     (reference: results/03_drift/decisions_seed0.jsonl)
Run from the package root (the folder with run_all.py).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p7 import config as C, data as D, models as M, drift, stream as S, attribution, sensor_health as SH, decision


# ---------- model v1 = booster + its own fitted pipeline (always shipped together) ----------
class ModelV1:
    def __init__(self, folder):
        import joblib, lightgbm as lgb
        self.booster = lgb.Booster(model_file=str(Path(folder) / "lightgbm_FD001_seed0.txt"))
        self.pipe = joblib.load(Path(folder) / "pipeline_FD001.joblib")      # needs the p7 package importable
        self.name = "LightGBM v1"

    def predict_df(self, df):
        """df: rows of ONE OR MORE engines, columns unit, cycle, op1-3, s1-s21, sorted by unit and cycle.
        Returns one prediction per row (remaining flights, capped model target)."""
        W, _ = self.pipe.transform(df)
        return np.clip(self.booster.predict(D.window_features(W)), 0, None)


# ---------- message <-> table ----------
def messages_to_frame(lines):
    """JSON messages (one per engine per flight) -> the table the pipeline expects.
    Sensors are matched by NAME ('s4_T50' -> 's4'), never by position."""
    rows = []
    for ln in lines:
        m = json.loads(ln)
        r = dict(unit=m["engine_id"], cycle=m["flight"], step=m["time_step"], **m["settings"])
        r.update({k.split("_")[0]: v for k, v in m["sensors"].items()})
        rows.append(r)
    df = pd.DataFrame(rows)
    missing = [c for c in C.SETTINGS + C.SENSORS if c not in df]
    if missing:
        raise ValueError(f"messages lack {missing}: the pipeline was fitted on all of them")
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    a = ap.parse_args(); R = Path(a.results)

    # A. model v1 from files
    model = ModelV1(R / "02_models" / "models")
    train, test, rul = D.load(a.data, "FD001"); train, test = D.add_rul(train, test, rul)
    last = (test.groupby("unit").cycle.transform("max") == test.cycle).to_numpy()
    p = model.predict_df(test)[last]; y = np.minimum(test.RUL.to_numpy()[last], C.RUL_CAP)
    ref = pd.read_csv(R / "02_models" / "model_runs.csv").query("model == 'LightGBM' and seed == 0").FD001_rmse.iloc[0]
    print(f"A. model v1, FD001 test RMSE {M.rmse(y, p):.3f}   (reference {ref:.3f})")

    # B. messages -> predictions. The sample holds live flights only; engines that joined part-way
    #    through their life have no earlier history in it, so their first windows are padded.
    lines = (R / "03_drift" / "stream_messages_sample.jsonl").read_text().splitlines()
    df = messages_to_frame(lines)
    df["predicted_rul"] = model.predict_df(df)
    print(f"B. {len(df)} messages, {df.unit.nunique()} engines; last prediction per engine:")
    print(df.groupby("unit").tail(1)[["unit", "cycle", "predicted_rul"]].head(5).round(1).to_string(index=False))

    # C. monitor rebuilt from FD001 train + saved thresholds (nothing re-calibrated here)
    from sklearn.model_selection import GroupShuffleSplit
    cfg = json.loads((R / "03_drift" / "drift_config.json").read_text())
    lim = json.loads((R / "05_sensor_health" / "sensor_health.json").read_text())["limits"]["robust"]
    mon = D.Pipeline(train)                                   # monitors' view, alpha = C.EMA_ALPHA (0.3)
    sm = mon.transform(train)[1]
    tr, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(train, groups=train.unit))
    twin = attribution.Twin(sm[tr]); res_ref = twin.residuals(sm[ho])
    decider = decision.Decider(SH.Robust(sm), lim, mon.sensors)
    pools = {fd: S.engine_pool(a.data, fd, fd) for fd in ("FD001", "FD002", "FD003")}
    sd_fault = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    saved = [json.loads(l) for l in (R / "03_drift" / "decisions_seed0.jsonl").read_text().splitlines()]
    for sc in ("conditions", "sensor_drift"):
        st = drift.make_stream(sc, 0, pools, model, mon, sd_fault)
        ev = decider.events(st, drift.detect(st, cfg["ddm_error_threshold_flights"], sm, cfg["calibrated"], twin, res_ref))
        ref_ev = [e for e in saved if e["scenario"] == sc]
        same = [(e["step"], e["action"]) for e in ev] == [(e["step"], e["action"]) for e in ref_ev]
        print(f"C. {sc}: {len(ev)} events, first: {ev[0]}   identical to saved results: {same}")


if __name__ == "__main__":
    main()
