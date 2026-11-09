"""Step-by-step preprocessing story for FD001: numbers before/after each step, written to story.json (no figures)."""
import json
import numpy as np
import pandas as pd
from . import config as C, data as D


def run(data_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    train_raw, test_raw, rul = D.load(data_dir, "FD001")
    s = {}
    s["step0_raw"] = dict(rows=len(train_raw), columns=train_raw.shape[1], numbers=int(train_raw.size),
                         engines=int(train_raw.unit.nunique()),
                         smallest_sensor_mean=round(float(train_raw[C.SENSORS].mean().min()), 3),
                         largest_sensor_mean=round(float(train_raw[C.SENSORS].mean().max()), 1),
                         missing_values=int(train_raw.isna().sum().sum()))
    train, test = D.add_rul(train_raw, test_raw, rul)
    life = train.groupby("unit").cycle.max()
    s["step2_target"] = dict(cap=C.RUL_CAP, rows_capped=int((train.RUL > C.RUL_CAP).sum()),
                             share_capped=round(float((train.RUL > C.RUL_CAP).mean()), 3),
                             life_min=int(life.min()), life_mean=round(float(life.mean()), 1), life_max=int(life.max()))
    pipe = D.Pipeline(train)
    dropped = [x for x in C.SENSORS if x not in pipe.sensors]
    s["step3_select"] = dict(sensors_before=21, sensors_after=len(pipe.sensors), kept=pipe.sensors,
                             dropped=dropped, dropped_symbols=[C.SYM[x] for x in dropped],
                             settings_dropped_in_FD001="op1, op2, op3 (one operating condition)",
                             distinct_values={x: int(train[x].nunique()) for x in C.SENSORS})
    z = pipe.scaler(train, np.zeros(len(train), dtype=int))
    ex = train.iloc[0]
    s["step4_scale"] = {x: dict(raw=float(ex[x]), mean=round(float(train[x].mean()), 3), std=round(float(train[x].std()), 3),
                                z=round(float(z[0, pipe.sensors.index(x)]), 2)) for x in ("s9", "s15", "s4")}
    sm = D.ema_per_engine(z, train.unit.to_numpy())
    e1 = (train.unit == 1).to_numpy(); j = pipe.sensors.index("s4")
    s["step5_smooth"] = dict(alpha=C.EMA_ALPHA, engine=1, sensor="s4 (T50)",
                             noise_before=round(float(np.diff(z[e1, j]).std()), 3),
                             noise_after=round(float(np.diff(sm[e1, j]).std()), 3))
    s["step5_smooth"]["reduction"] = round(1 - s["step5_smooth"]["noise_after"] / s["step5_smooth"]["noise_before"], 3)
    sm_m = D.ema_per_engine(z, train.unit.to_numpy(), C.MODEL_EMA_ALPHA)
    s["step5_smooth"]["model_alpha"] = C.MODEL_EMA_ALPHA
    s["step5_smooth"]["noise_after_model_alpha"] = round(float(np.diff(sm_m[e1, j]).std()), 3)
    s["step5_smooth"]["reduction_model_alpha"] = round(1 - s["step5_smooth"]["noise_after_model_alpha"] / s["step5_smooth"]["noise_before"], 3)
    X, y, g = D.training_set(pipe, train)
    F = D.window_features(X)                                   # what LightGBM actually receives
    s["step6_windows"] = dict(window=C.WINDOW, statistics=["last", "mean", "std", "min", "max", "slope"],
                              features=int(F.shape[1]), training_windows=int(F.shape[0]),
                              windows_shape=" x ".join(map(str, X.shape)),    # windows x flights x sensors (LSTM input)
                              matrix=f"{F.shape[0]} x {F.shape[1]}")          # windows x features (LightGBM input)
    (out / "story.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s