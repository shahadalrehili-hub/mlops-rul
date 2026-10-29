"""Preliminary test for the research gap: can a data-driven 'twin' tell a faulty sensor from normal wear?

Twin: for each kept sensor, a ridge regression that predicts it (z-scored, smoothed) from the other 13,
fitted on 80 FD001 training engines. Wear moves all related sensors together, so the twin should
still predict them well; a faulty sensor breaks that relation, so its residual should grow.

Checks:
  1. wear      held-out training engines (full lives): residual in the first vs last 30 flights
  2. faults    FD001 test engines with T50 drift (1, 2, 3 sd), stuck, spikes vs the same engines clean:
               AUC of the T50 residual over each engine's last 30 flights
  3. fault mode FD003 test engines vs FD001 test engines: AUC of the median residual (all sensors)
Preliminary: one sensor, simulated faults, no tuning.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from . import config as C, data as D, stream as S

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


class Twin:
    def __init__(self, Z):
        n = Z.shape[1]; self.m = []
        for j in range(n):
            o = [k for k in range(n) if k != j]
            self.m.append((o, Ridge(alpha=1.0).fit(Z[:, o], Z[:, j])))
        self.sd = self.residuals(Z, raw=True).std(0)

    def residuals(self, Z, raw=False):
        r = np.column_stack([Z[:, j] - m.predict(Z[:, o]) for j, (o, m) in enumerate(self.m)])
        return r if raw else r / self.sd


def smoothed(pipe, df):
    return pipe.transform(df)[1]


def engine_tail_scores(twin, pipe, df, j, tail=30):
    sm = smoothed(pipe, df); r = np.abs(twin.residuals(sm)); u = df.unit.to_numpy()
    rows = []
    for e in np.unique(u):
        k = np.where(u == e)[0][-tail:]
        rows.append(dict(unit=e, sensor=r[k, j].mean(), median_all=np.median(r[k].mean(0)), max_all=r[k].mean(0).max()))
    return pd.DataFrame(rows)


def run(data_dir, out, pipe, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    train, test, rul = D.load(data_dir, "FD001"); train, test = D.add_rul(train, test, rul)
    tr, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(train, groups=train.unit))
    Ztr = smoothed(pipe, train.iloc[tr]); twin = Twin(Ztr)
    j = pipe.sensors.index(C.FAULT_SENSOR)
    res = {}

    # 1 wear: held-out engines
    h = train.iloc[ho].reset_index(drop=True); sm = smoothed(pipe, h); r = np.abs(twin.residuals(sm))
    first = h.groupby("unit").cumcount().to_numpy() < 30
    last = (h.groupby("unit").cycle.transform("max") - h.cycle).to_numpy() < 30
    res["wear"] = dict(engines=int(h.unit.nunique()),
                       sensor_value_change_sd=round(float(sm[last, j].mean() - sm[first, j].mean()), 2),
                       residual_first30=round(float(r[first, j].mean()), 3), residual_last30=round(float(r[last, j].mean()), 3),
                       median_residual_first30=round(float(np.median(r[first].mean(0))), 3),
                       median_residual_last30=round(float(np.median(r[last].mean(0))), 3))

    # 2 sensor faults on FD001 test engines
    sd = float(train[C.FAULT_SENSOR].std()); rng = np.random.default_rng(seed)
    clean = engine_tail_scores(twin, pipe, test, j)
    res["faults"] = {}
    variants = {"drift 1 sd": ("sensor_drift", 1), "drift 2 sd": ("sensor_drift", 2), "drift 3 sd": ("sensor_drift", 3),
                "stuck": ("sensor_stuck", 1), "spikes": ("sensor_spikes", 1)}
    curves = {}
    for name, (kind, mag) in variants.items():
        parts = []
        for u, e in test.groupby("unit"):
            eng = S.inject(dict(rows=e.reset_index(drop=True), fault=None, src="FD001", unit=u, rul_last=0, tag=""), kind, sd * (mag / 3 if kind == "sensor_drift" else 1), rng)
            parts.append(eng["rows"])
        bad = pd.concat(parts).reset_index(drop=True)
        f = engine_tail_scores(twin, pipe, bad, j)
        y = np.r_[np.zeros(len(clean)), np.ones(len(f))]
        res["faults"][name] = dict(auc_sensor_residual=round(float(roc_auc_score(y, np.r_[clean.sensor, f.sensor])), 3),
                                   auc_raw_value=None)
        # baseline without the twin: the raw smoothed T50 value itself
        v0 = pd.Series(smoothed(pipe, test)[:, j]).groupby(test.unit.to_numpy()).apply(lambda s: s.iloc[-30:].mean())
        v1 = pd.Series(smoothed(pipe, bad)[:, j]).groupby(bad.unit.to_numpy()).apply(lambda s: s.iloc[-30:].mean())
        res["faults"][name]["auc_raw_value"] = round(float(roc_auc_score(y, np.r_[v0.values, v1.values])), 3)
        if name == "drift 3 sd":
            curves["bad"] = bad
    # 3 fault mode
    tr3, te3, r3 = D.load(data_dir, "FD003"); _, te3 = D.add_rul(tr3, te3, r3)
    f3 = engine_tail_scores(twin, pipe, te3, j)
    y = np.r_[np.zeros(len(clean)), np.ones(len(f3))]
    res["fault_mode_FD003"] = dict(auc_median_residual=round(float(roc_auc_score(y, np.r_[clean.median_all, f3.median_all])), 3),
                                   auc_max_residual=round(float(roc_auc_score(y, np.r_[clean.max_all, f3.max_all])), 3))
    res["note"] = "AUC 0.5 = cannot tell apart, 1.0 = perfect. Preliminary: one sensor (T50), simulated faults, no tuning."
    (out / "attribution_pilot.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    _plot(twin, pipe, h, curves["bad"], test, j, res, out)
    return res


def _plot(twin, pipe, h, bad, test, j, res, out):
    c = C.COLORS
    u = h.unit.iloc[0]; e = h[h.unit == u]; sm = smoothed(pipe, e); r = twin.residuals(sm)[:, j]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].plot(e.cycle, sm[:, j], color=c["grey"], label="T50 value (z)")
    ax[0].plot(e.cycle, r, color=c["orange"], lw=2, label="T50 twin residual")
    ax[0].set_title(f"Normal wear, held-out engine {u}: value rises, residual stays flat"); ax[0].set_xlabel("flight")
    ax[0].legend(frameon=False, fontsize=9)
    uu = test.groupby("unit").cycle.max().idxmax()
    for df, col, lab in ((test, c["blue"], "clean"), (bad, c["red"], "T50 drift, 3 sd")):
        ee = df[df.unit == uu]; rr = twin.residuals(smoothed(pipe, ee))[:, j]
        ax[1].plot(ee.cycle, rr, color=col, lw=1.8, label=lab)
    ax[1].set_title(f"Test engine {uu}: drifting sensor breaks the twin"); ax[1].set_xlabel("flight"); ax[1].set_ylabel("T50 residual (sd)")
    ax[1].legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(out / "twin_residuals.png", dpi=160); plt.close(fig)

    names = list(res["faults"]); a1 = [res["faults"][n]["auc_sensor_residual"] for n in names]; a0 = [res["faults"][n]["auc_raw_value"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 3.8)); x = np.arange(len(names)); w = .38
    ax.bar(x - w / 2, a0, w, color=c["grey"], label="raw T50 value (no twin)"); ax.bar(x + w / 2, a1, w, color=c["orange"], label="T50 twin residual")
    ax.axhline(0.5, color=c["navy"], ls=":", lw=1); ax.set_xticks(x, names); ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUC: faulty vs clean engines"); ax.set_title("Telling a faulty sensor from normal wear (preliminary)")
    ax.legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(out / "fault_vs_wear_auc.png", dpi=160); plt.close(fig)
