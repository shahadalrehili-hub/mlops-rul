import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from . import config as C, data as D, stream as S


class Twin:
    def __init__(self, Z):
        n = Z.shape[1]
        self.m = []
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
    sm = smoothed(pipe, df)
    r = np.abs(twin.residuals(sm))
    u = df.unit.to_numpy()
    rows = []
    for e in np.unique(u):
        k = np.where(u == e)[0][-tail:]
        rows.append(dict(unit=e, sensor=r[k, j].mean(), median_all=np.median(r[k].mean(0)), max_all=r[k].mean(0).max()))
    return pd.DataFrame(rows)


def run(data_dir, out, pipe, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    train, test, rul = D.load(data_dir, "FD001")
    train, test = D.add_rul(train, test, rul)
    tr, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(train, groups=train.unit))
    Ztr = smoothed(pipe, train.iloc[tr])
    twin = Twin(Ztr)
    j = pipe.sensors.index(C.FAULT_SENSOR)
    res = {}

    h = train.iloc[ho].reset_index(drop=True)
    sm = smoothed(pipe, h)
    r = np.abs(twin.residuals(sm))
    first = h.groupby("unit").cumcount().to_numpy() < 30
    last = (h.groupby("unit").cycle.transform("max") - h.cycle).to_numpy() < 30
    res["wear"] = dict(engines=int(h.unit.nunique()),
                       sensor_value_change_sd=round(float(sm[last, j].mean() - sm[first, j].mean()), 2),
                       residual_first30=round(float(r[first, j].mean()), 3), residual_last30=round(float(r[last, j].mean()), 3),
                       median_residual_first30=round(float(np.median(r[first].mean(0))), 3),
                       median_residual_last30=round(float(np.median(r[last].mean(0))), 3))

    sd = float(train[C.FAULT_SENSOR].std())
    rng = np.random.default_rng(seed)
    clean = engine_tail_scores(twin, pipe, test, j)
    res["faults"] = {}
    variants = {"drift 1 sd": ("sensor_drift", 1), "drift 2 sd": ("sensor_drift", 2), "drift 3 sd": ("sensor_drift", 3),
                "stuck": ("sensor_stuck", 1), "spikes": ("sensor_spikes", 1)}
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
        v0 = pd.Series(smoothed(pipe, test)[:, j]).groupby(test.unit.to_numpy()).apply(lambda s: s.iloc[-30:].mean())
        v1 = pd.Series(smoothed(pipe, bad)[:, j]).groupby(bad.unit.to_numpy()).apply(lambda s: s.iloc[-30:].mean())
        res["faults"][name]["auc_raw_value"] = round(float(roc_auc_score(y, np.r_[v0.values, v1.values])), 3)
    tr3, te3, r3 = D.load(data_dir, "FD003")
    _, te3 = D.add_rul(tr3, te3, r3)
    f3 = engine_tail_scores(twin, pipe, te3, j)
    y = np.r_[np.zeros(len(clean)), np.ones(len(f3))]
    res["fault_mode_FD003"] = dict(auc_median_residual=round(float(roc_auc_score(y, np.r_[clean.median_all, f3.median_all])), 3),
                                   auc_max_residual=round(float(roc_auc_score(y, np.r_[clean.max_all, f3.max_all])), 3))
    res["note"] = "AUC 0.5 = cannot tell apart, 1.0 = perfect. Preliminary: one sensor (T50), simulated faults, no tuning."
    (out / "attribution_pilot.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res