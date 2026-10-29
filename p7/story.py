"""Step-by-step preprocessing story for FD001: numbers before/after each step, plus one figure per step."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C, data as D

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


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
    s["step6_windows"] = dict(window=C.WINDOW, statistics=["last", "mean", "std", "min", "max", "slope"],
                              features=len(pipe.sensors) * 6, training_windows=int(len(X)),
                              matrix=f"{len(X)} x {len(pipe.sensors) * 6}")
    (out / "story.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    _figures(train, z, sm, pipe, out, sm_m)
    return s


def _figures(train, z, sm, pipe, out, sm_m):
    c = C.COLORS
    # 1 raw scales
    m = train[C.SENSORS].mean()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar([f"{x}\n{C.SYM[x]}" for x in C.SENSORS], m.values, color=c["blue"])
    ax.set_yscale("log"); ax.set_ylabel("mean value (log scale)")
    ax.set_title("Step 0 - raw sensors live on very different scales (FD001 train)")
    ax.tick_params(axis="x", labelsize=7); fig.tight_layout(); fig.savefig(out / "step0_raw_scales.png", dpi=160); plt.close(fig)
    # 2 target
    e = train[train.unit == 1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(e.cycle, e.RUL, ls="--", color=c["grey"], label="true remaining life")
    ax.plot(e.cycle, e.RUL_capped, color=c["orange"], lw=2.2, label=f"target, capped at {C.RUL_CAP}")
    ax.set_xlabel("flight (cycle)"); ax.set_ylabel("remaining flights"); ax.legend(frameon=False)
    ax.set_title("Step 2 - derived target for engine 1"); fig.tight_layout(); fig.savefig(out / "step2_target.png", dpi=160); plt.close(fig)
    # 3 distinct values
    nun = train[C.SENSORS].nunique()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    cols = [c["grey"] if x not in pipe.sensors else c["blue"] for x in C.SENSORS]
    ax.bar([f"{x}\n{C.SYM[x]}" for x in C.SENSORS], nun.values, color=cols)
    ax.set_yscale("log"); ax.set_ylabel("distinct values (log)")
    ax.set_title("Step 3 - grey sensors have 2 or fewer distinct values: dropped")
    ax.tick_params(axis="x", labelsize=7); fig.tight_layout(); fig.savefig(out / "step3_constant_sensors.png", dpi=160); plt.close(fig)
    # 4 scaling
    pick = ["s9", "s15", "s4"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].boxplot([train[x] for x in pick]); axes[0].set_xticks([1, 2, 3], [f"{x} {C.SYM[x]}" for x in pick]); axes[0].set_yscale("log")
    axes[0].set_title("before: raw units (log)")
    axes[1].boxplot([z[:, pipe.sensors.index(x)] for x in pick]); axes[1].set_xticks([1, 2, 3], [f"{x} {C.SYM[x]}" for x in pick])
    axes[1].set_title("after: z-score, one shared scale")
    fig.suptitle("Step 4 - z-score normalization"); fig.tight_layout(); fig.savefig(out / "step4_zscore.png", dpi=160); plt.close(fig)
    # 5 smoothing
    j = pipe.sensors.index("s4"); m1 = (train.unit == 1).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(train.cycle[m1], z[m1, j], color=c["grey"], lw=1, label="z-scored T50")
    ax.plot(train.cycle[m1], sm[m1, j], color=c["orange"], lw=2.2, label=f"EMA, alpha = {C.EMA_ALPHA} (monitors)")
    ax.plot(train.cycle[m1], sm_m[m1, j], color=c["navy"], lw=2.2, label=f"EMA, alpha = {C.MODEL_EMA_ALPHA} (base model)")
    ax.set_xlabel("flight (cycle)"); ax.set_ylabel("T50 (z)"); ax.legend(frameon=False)
    ax.set_title("Step 5 - smoothing removes flight-to-flight noise (engine 1)")
    fig.tight_layout(); fig.savefig(out / "step5_ema.png", dpi=160); plt.close(fig)
    # 6 window
    k = np.where(m1)[0][-30:]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(train.cycle[m1], sm[m1, j], color=c["grey"], lw=1)
    ax.plot(train.cycle.iloc[k], sm[k, j], color=c["orange"], lw=2.5, label="last 30 flights = one input window")
    t = np.arange(30) - 14.5; sl = (sm[k, j] * t).sum() / (t ** 2).sum()
    ax.plot(train.cycle.iloc[k], sm[k, j].mean() + sl * t, color=c["navy"], ls="--", label=f"slope = {sl:.3f} z / flight")
    ax.set_xlabel("flight (cycle)"); ax.set_ylabel("T50 (z, smoothed)"); ax.legend(frameon=False)
    ax.set_title("Step 6 - each window becomes last, mean, std, min, max, slope")
    fig.tight_layout(); fig.savefig(out / "step6_window.png", dpi=160); plt.close(fig)
