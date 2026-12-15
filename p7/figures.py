import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C

OLD, NEW_C = C.COLORS["grey"], C.COLORS["navy"]
NEW = {"conditions": ("FD002", "new conditions"), "fault_mode": ("FD003", "new fault mode"),
       "conditions_fault": ("FD004", "both")}
FAULTS = {"sensor_drift": "Drift", "sensor_stuck": "Stuck", "sensor_spikes": "Spikes", "sensor_multi": "4-5 sensors"}


def _axes(ylabel, top):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, top)
    return fig, ax


def _bars(ax, x, vals, width, color, label, fmt, pad):
    bars = ax.bar(x, vals, width, color=color, label=label)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + pad, fmt(v), ha="center", va="bottom", fontsize=9.5)


def _pair(ax, labels, first, second, names, fmt, pad, loc="best"):
    x = np.arange(len(labels))
    w = 0.36
    _bars(ax, x - w / 2 - 0.01, first, w, OLD, names[0], fmt, pad)
    _bars(ax, x + w / 2 + 0.01, second, w, NEW_C, names[1], fmt, pad)
    ax.set_xticks(x, labels)
    ax.legend(frameon=False, loc=loc)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def retrain_rmse(rtr, path):
    r = rtr.set_index("scenario")
    keys = [k for k in NEW if k in r.index]
    before = [r.loc[k, NEW[k][0] + "_before"] for k in keys]
    after = [r.loc[k, NEW[k][0] + "_after"] for k in keys]
    fig, ax = _axes("test RMSE (cycles)", max(before) * 1.2)
    _pair(ax, ["\n".join(NEW[k]) for k in keys], before, after,
          ("before RETRAIN", "after RETRAIN"), lambda v: f"{v:.2f}", max(before) * 0.015,
          "upper center")
    ax.set_title("Test error before RETRAIN (FD001 model) and after (FD001 + new data)", fontsize=10.5)
    _save(fig, path)


def faulty_caught(decs, path):
    d = decs.set_index("scenario")
    keys = [k for k in FAULTS if k in d.index]
    vals = [100 * d.loc[k, "faulty_caught"] for k in keys]
    fig, ax = _axes("faulty engines caught (%)", 105)
    x = np.arange(len(keys))
    _bars(ax, x, vals, 0.5, NEW_C, None, lambda v: f"{v:.0f}%", 1.5)
    ax.set_xticks(x, [FAULTS[k] for k in keys])
    ax.set_title("Sensor faults: share of faulty engines that got the right alert")
    _save(fig, path)


def psi_speed(dsum, path):
    cal = dsum[(dsum.setting == "calibrated") & dsum.detector.isin(["PSI", "PSI on residuals"])]
    cal = cal.set_index(["scenario", "detector"])
    keys = [k for k in NEW if (k, "PSI") in cal.index]
    std = [cal.loc[(k, "PSI"), "delay_mean"] for k in keys]
    res = [cal.loc[(k, "PSI on residuals"), "delay_mean"] for k in keys]
    fig, ax = _axes("steps to first alarm", max(std) * 1.2)
    _pair(ax, ["\n".join(NEW[k]) for k in keys], std, res, ("PSI on sensors", "PSI on twin residuals"),
          lambda v: f"{v:.0f}", max(std) * 0.015, "upper right")
    ax.set_title("Both PSI calibrated to zero false alarms: time to detect")
    _save(fig, path)


def run(out, rtr=None, decs=None, dsum=None):
    out.mkdir(parents=True, exist_ok=True)
    if rtr is not None:
        retrain_rmse(rtr, out / "retrain_rmse.png")
    if decs is not None:
        faulty_caught(decs, out / "faulty_engines_caught.png")
    if dsum is not None:
        psi_speed(dsum, out / "psi_speed.png")