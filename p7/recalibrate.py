"""Software recalibration test: replace a flagged sensor by a virtual sensor and check the RUL model recovers.

Virtual sensor. The robust majority model describes healthy engines with 2 numbers h (the 2 main directions in
which the 14 sensors move together, fitted on FD001 train). For a flight of an engine with flagged sensors F,
h is estimated by least squares from the OTHER sensors only, and the flagged sensors are replaced by what h
predicts:   z_F = mu_F + B_F h,   h = argmin || z_O - mu_O - B_O h ||,   then back to raw units with the
model's own scaling statistics. Nothing is tuned.

When. From the step of the RECALIBRATE event on (engine and sensors named in the event), going forward only.
Flights before the alarm keep their faulty values (also inside the model's 30-flight window).

Questions
  0. cost on healthy engines: FD001 test, T50 replaced by its virtual value on every flight
  1. sensor faults: RUL error of the recalibrated engines after the event, (a) clean (injection undone),
     (b) faulty, as deployed today, (c) after software recalibration
  2. harm of wrong recalibrations: same comparison on engines recalibrated by mistake (fault_mode stream)

    python -m p7.recalibrate --data PATH/TO/data/raw --results results
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from . import config as C, data as D, stream as S, drift, attribution, sensor_health as SH, decision

SCEN = ["none", "sensor_drift", "sensor_stuck", "sensor_spikes", "fault_mode", "conditions"]


class Virtual:
    def __init__(self, robust, scaler):
        self.mu, self.B = robust.mu, robust.B
        self.mean = scaler.mean.to_numpy()[0]; self.std = scaler.std.to_numpy()[0]; self.sensors = scaler.sensors

    def replace(self, df, rows, names):
        """Return raw values of sensors `names` on `rows` of df, estimated from the other sensors."""
        F = [self.sensors.index(n) for n in names]; O = [j for j in range(len(self.sensors)) if j not in F]
        z = (df.loc[rows, self.sensors].to_numpy(dtype=float) - self.mean) / self.std
        h = np.linalg.lstsq(self.B[O], (z[:, O] - self.mu[O]).T, rcond=None)[0].T
        zF = self.mu[F] + h @ self.B[F].T
        return self.mean[F] + self.std[F] * zF


def live_predictions(model, df):
    """Predictions for the live rows of a built stream, aligned with drift.make_stream's st['df']."""
    order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
    P = model.predict_df(df.iloc[order]); inv = np.empty_like(order); inv[order] = np.arange(len(order))
    return P[inv][(df.step >= 0).to_numpy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/07_recalibration"); ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args(); R = Path(a.results); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import joblib, lightgbm as lgb

    class ModelV1:
        def __init__(self, f):
            self.b = lgb.Booster(model_file=str(f / "lightgbm_FD001_seed0.txt")); self.pipe = joblib.load(f / "pipeline_FD001.joblib")
        def predict_df(self, df):
            return np.clip(self.b.predict(D.window_features(self.pipe.transform(df)[0])), 0, None)

    model = ModelV1(R / "02_models" / "models")
    cfg = json.loads((R / "03_drift" / "drift_config.json").read_text())
    lim = json.loads((R / "05_sensor_health" / "sensor_health.json").read_text())["limits"]["robust"]
    train, test, rul = D.load(a.data, "FD001"); train, test = D.add_rul(train, test, rul)
    mon = D.Pipeline(train); sm = mon.transform(train)[1]
    from sklearn.model_selection import GroupShuffleSplit
    tr, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(train, groups=train.unit))
    twin = attribution.Twin(sm[tr]); res_ref = twin.residuals(sm[ho])
    robust = SH.Robust(sm); decider = decision.Decider(robust, lim, mon.sensors)
    virt = Virtual(robust, model.pipe.scaler)
    assert virt.sensors == mon.sensors

    # 0. cost of the virtual sensor on healthy engines (FD001 test set, last flight, as the official metric)
    last = (test.groupby("unit").cycle.transform("max") == test.cycle).to_numpy(); y = np.minimum(test.RUL.to_numpy()[last], C.RUL_CAP)
    tv = test.astype({c: float for c in C.SENSORS}); tv.loc[:, [C.FAULT_SENSOR]] = virt.replace(tv, tv.index, [C.FAULT_SENSOR])
    cost = {"real_T50": round(float(np.sqrt(np.mean((model.predict_df(test)[last] - y) ** 2))), 3),
            "virtual_T50": round(float(np.sqrt(np.mean((model.predict_df(tv)[last] - y) ** 2))), 3)}
    print(f"0. FD001 test RMSE with real T50 {cost['real_T50']}, with virtual T50 on every flight {cost['virtual_T50']}")

    pools = {fd: S.engine_pool(a.data, fd, fd) for fd in ("FD001", "FD002", "FD003")}
    sd_fault = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    orig = {e["unit"]: e["rows"].set_index("cycle")[C.FAULT_SENSOR] for e in pools["FD001"]}   # T50 as recorded
    rows = []
    for sc in SCEN:
        for seed in range(a.seeds):
            st = drift.make_stream(sc, seed, pools, model, mon, sd_fault)
            ev = decider.events(st, drift.detect(st, cfg["ddm_error_threshold_flights"], sm, cfg["calibrated"], twin, res_ref))
            df, _ = S.build(sc, pools, seed, sd_fault); df = df.rename(columns={"engine": "unit"})
            df = df.astype({c: float for c in C.SENSORS}); fixed = df.copy(); clean = df.copy()
            m = (df.source == "FD001").to_numpy()
            clean.loc[m, C.FAULT_SENSOR] = [orig[u][c] for u, c in zip(df.src_unit[m], df.cycle[m])]
            rec = [e for e in ev if e["action"] == "RECALIBRATE"]
            for e in rec:
                names = [s.split(" ")[0] for s in e["sensors"]]
                idx = df.index[(df.unit == e["engine"]) & (df.step >= e["step"])]
                fixed.loc[idx, names] = virt.replace(df, idx, names)
            P = {k: live_predictions(model, d) for k, d in (("clean", clean), ("faulty", df), ("fixed", fixed))}
            L = st["df"]; y = np.minimum(L.rul.to_numpy(), C.RUL_CAP)
            assert np.allclose(P["faulty"] - y, st["err"])                       # same predictions as the monitor run
            for e in rec:
                sel = ((L.unit == e["engine"]) & (L.step >= e["step"])).to_numpy()
                right = sc.startswith("sensor") and L.fault[sel].iloc[0] != "" and any(s.startswith(C.FAULT_SENSOR + " ") for s in e["sensors"])
                rows.append(dict(scenario=sc, seed=seed, engine=e["engine"], sensors=";".join(e["sensors"]), flights=int(sel.sum()),
                                 correct_alarm=bool(right),
                                 **{f"mae_{k}": float(np.mean(np.abs(P[k][sel] - y[sel]))) for k in P}))
            print(f"  {sc:14s} seed {seed}: {len(rec)} RECALIBRATE events")
    r = pd.DataFrame(rows); r.to_csv(out / "recalibration_runs.csv", index=False)
    s = (r.groupby(["scenario", "correct_alarm"]).apply(lambda g: pd.Series(dict(
            engines=len(g), flights=int(g.flights.sum()),
            mae_clean=np.average(g.mae_clean, weights=g.flights), mae_faulty=np.average(g.mae_faulty, weights=g.flights),
            mae_fixed=np.average(g.mae_fixed, weights=g.flights))), include_groups=False).round(2).reset_index())
    s.to_csv(out / "recalibration_summary.csv", index=False)
    (out / "recalibration.json").write_text(json.dumps(dict(virtual_sensor_cost_FD001_test_rmse=cost, seeds=list(range(a.seeds)),
        method="virtual sensor from the other sensors, 2-component healthy model; applied from the RECALIBRATE step on"), indent=2))
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
