"""Sensor-health monitor: which sensor of which engine is faulty, and since when.

Engine wear moves the sensors together; a faulty sensor breaks away from the others. Two ways to model
"what each sensor should read" (both fitted on the FD001 training engines, healthy data only):

  loo     leave-one-out twin: each sensor predicted from the other 13 (ridge). Weak point: when two
          sensors fail together, each one is predicted partly from the other faulty one.
  robust  majority model: the engine's state h (2 numbers, the 2 main directions in which the 14
          sensors move together, PCA) is estimated from ALL sensors with a robust fit (Tukey
          biweight, IRLS) that ignores sensors that disagree with the majority; then every sensor is
          compared with what h predicts. Works while the faulty sensors are a minority.

Per engine and per sensor, a two-sided CUSUM accumulates the standardised residual flight by flight;
an alarm names the engine, the sensor and the flight. The CUSUM limit is set by 5-fold cross-fitting on
the 100 training engines (fit on 80, score the 20 held-out healthy engines, repeat): the limit is the
95th percentile of the held-out engines' largest CUSUM, i.e. at most about 5% of healthy engines raise any
sensor alarm over their whole life. Final models are then fitted on all 100 training engines.

Test: FD001 test engines (healthy as recorded) with faults injected from a random flight onward into
m = 1, 2 or 3 random sensors at once (same fault, same direction, the worst case):
  drift_3sd  bias growing to 3 sd over 100 flights     drift_1sd  same, to 1 sd
  stuck      sensor frozen at its value at onset        spikes     +6 sd on 5% of flights
The same engines without faults measure false alarms. Limits: faults are simulated; C-MAPSS has no
recorded sensor faults.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from . import config as C, data as D
from .attribution import Twin

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
FAULTS = ["drift_3sd", "drift_1sd", "stuck", "spikes"]
N_FAULTY = [1, 2, 3]
SEEDS = [0, 1, 2]
K_CUSUM = 0.5          # CUSUM allowance (in sd of the healthy residual)
MIN_AFTER = 40         # flights recorded after the fault starts
FA_TARGET = 0.95       # limit = this quantile of healthy held-out engines' largest CUSUM


class Robust:
    """Low-rank 'majority' model of healthy sensors with a robust per-row fit."""
    def __init__(self, Z, k=2, c=4.685, iters=10):
        self.mu = Z.mean(0)
        self.B = np.linalg.svd(Z - self.mu, full_matrices=False)[2][:k].T          # 14 x k
        self.c, self.iters = c, iters
        self.s = (Z - self.mu - self._fit(Z)).std(0)

    def _fit(self, Z):
        X = Z - self.mu; B = self.B
        h = X @ B                                                                   # least squares start
        for _ in range(self.iters):
            r = X - h @ B.T
            s = getattr(self, "s", r.std(0) + 1e-9)
            u = r / (self.c * s)
            w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 1e-6)                     # Tukey biweight
            BtWB = np.einsum("ij,nj,jk->nik", B.T, w, B) + 1e-6 * np.eye(B.shape[1])
            BtWx = np.einsum("ij,nj->ni", B.T, w * X)
            h = np.linalg.solve(BtWB, BtWx[..., None])[..., 0]
        return h @ B.T

    def residuals(self, Z):
        return (Z - self.mu - self._fit(Z)) / self.s


class LOO:
    def __init__(self, Z):
        self.t = Twin(Z)

    def residuals(self, Z):
        return self.t.residuals(Z)


def cusum_max(r, units):
    """Running two-sided CUSUM per engine and sensor -> statistic per row (n x p)."""
    out = np.zeros_like(r)
    for u in np.unique(units):
        idx = np.where(units == u)[0]; sp = np.zeros(r.shape[1]); sn = np.zeros(r.shape[1])
        for i in idx:
            sp = np.maximum(0, sp + r[i] - K_CUSUM); sn = np.maximum(0, sn - r[i] - K_CUSUM)
            out[i] = np.maximum(sp, sn)
    return out


def inject(df, sensors, kind, onset, sd, rng):
    df = df.copy(); n = len(df); t = np.arange(n) - onset; on = t >= 0
    for s in sensors:
        x = df[s].to_numpy(dtype=float)
        if kind.startswith("drift"):
            mag = 3 if kind == "drift_3sd" else 1
            x = x + on * np.minimum(np.maximum(t, 0) / 100, 1) * mag * sd[s]
        elif kind == "stuck":
            x = np.where(on, x[onset], x)
        elif kind == "spikes":
            x = x + on * (rng.random(n) < 0.05) * 6 * sd[s]
        df[s] = x
    return df


def run(data_dir, out, pipe, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    train, test, rul = D.load(data_dir, "FD001"); train, test = D.add_rul(train, test, rul)
    sens = pipe.sensors; sym = [C.SYM[s] for s in sens]
    sm_tr = pipe.transform(train)[1]
    ut = train.unit.to_numpy(); sd = train[sens].std()
    held = {"loo": [], "robust": []}
    for fit, cal in GroupKFold(5).split(train, groups=ut):                       # cross-fitted calibration
        for m, M in (("loo", LOO(sm_tr[fit])), ("robust", Robust(sm_tr[fit]))):
            st = cusum_max(M.residuals(sm_tr[cal]), ut[cal])
            held[m] += list(pd.DataFrame(st).groupby(ut[cal]).max().max(axis=1).values)
    limits = {m: float(np.quantile(v, FA_TARGET)) for m, v in held.items()}
    models = {"loo": LOO(sm_tr), "robust": Robust(sm_tr)}

    units = [u for u, g in test.groupby("unit") if len(g) >= 30 + MIN_AFTER]
    clean = test[test.unit.isin(units)].reset_index(drop=True)
    stat_clean = {m: cusum_max(M.residuals(pipe.transform(clean)[1]), clean.unit.to_numpy()) for m, M in models.items()}
    rows = []
    for sd_seed in SEEDS:
        rng = np.random.default_rng(100 + sd_seed)
        for kind in FAULTS:
            for m_f in N_FAULTY:
                parts, truth = [], {}
                for u in units:
                    e = clean[clean.unit == u].reset_index(drop=True)
                    onset = int(rng.integers(30, len(e) - MIN_AFTER + 1))
                    bad = list(rng.choice(len(sens), m_f, replace=False))
                    truth[u] = (onset, set(bad))
                    parts.append(inject(e, [sens[j] for j in bad], kind, onset, sd, rng))
                dfb = pd.concat(parts).reset_index(drop=True); ub = dfb.unit.to_numpy()
                smb = pipe.transform(dfb)[1]
                for mname, M in models.items():
                    st = cusum_max(M.residuals(smb), ub); lim = limits[mname]
                    for u in units:
                        idx = np.where(ub == u)[0]; onset, bad = truth[u]; S = st[idx]
                        alarm = S > lim; any_t = np.where(alarm.any(1))[0]
                        pre = any_t[any_t < onset]; post = any_t[any_t >= onset]
                        flagged = set(np.where(alarm[onset:].any(0))[0]) if len(post) else set()
                        top = set(np.argsort(-S[-1])[:m_f])
                        rows.append(dict(seed=sd_seed, fault=kind, n_faulty=m_f, method=mname, unit=u,
                                         false_alarm_before=len(pre) > 0, detected=len(post) > 0,
                                         delay=(post[0] - onset) if len(post) else np.nan,
                                         recall=len(flagged & bad) / m_f if len(post) else 0.0,
                                         precision=len(flagged & bad) / len(flagged) if flagged else np.nan,
                                         all_found=bad <= flagged, top_m_correct=top == bad,
                                         faulty=",".join(sym[j] for j in sorted(bad))))
    runs = pd.DataFrame(rows); runs.to_csv(out / "sensor_health_runs.csv", index=False)
    summ = (runs.groupby(["method", "fault", "n_faulty"])
            .agg(detected=("detected", "mean"), delay=("delay", "median"), all_faulty_flagged=("all_found", "mean"),
                 precision=("precision", "mean"), top_m_correct=("top_m_correct", "mean"),
                 false_alarm_before_onset=("false_alarm_before", "mean"), trials=("unit", "size")).round(3).reset_index())
    summ.to_csv(out / "sensor_health_summary.csv", index=False)
    fa_clean = {m: float((pd.DataFrame(stat_clean[m] > limits[m]).groupby(clean.unit.to_numpy()).any().any(axis=1)).mean())
                for m in models}
    # which sensors can be covered at all: single-sensor faults, detection and correct naming per sensor
    one = runs[(runs.n_faulty == 1) & (runs.fault == "drift_3sd")]
    per_sensor = one.groupby(["method", "faulty"]).agg(detected=("detected", "mean"), named=("top_m_correct", "mean")).round(2)
    per_sensor.reset_index().to_csv(out / "sensor_health_per_sensor.csv", index=False)
    res = dict(limits=limits, clean_engines=len(units), false_alarm_rate_clean_test_engines=fa_clean,
               trials_per_cell=len(units) * len(SEEDS), fit="all 100 FD001 train engines", calibration=f"5-fold cross-fit on train engines, limit = {FA_TARGET:.0%} quantile of held-out engines' max CUSUM",
               heldout_false_alarm_rate={m: float(np.mean(np.array(v) > limits[m])) for m, v in held.items()},
               note="detected = any alarm after onset; all_faulty_flagged = every faulty sensor named; precision = share of named sensors that are faulty; top_m_correct = the m sensors with the largest CUSUM at the end are exactly the faulty ones.")
    (out / "sensor_health.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    _alerts(models["robust"], pipe, clean, sens, sd, limits["robust"], out)
    _plots(summ, per_sensor, out)
    return summ, res, per_sensor, models["robust"]


def _alerts(M, pipe, clean, sens, sd, lim, out):
    """Example alerts: three engines, two sensors drifting from flight 60."""
    rng = np.random.default_rng(7); us = list(clean.unit.unique()[:3]); parts = []
    for u in us:
        e = clean[clean.unit == u].reset_index(drop=True)
        parts.append(inject(e, ["s4", "s11"], "drift_3sd", 60, sd, rng) if u != us[1] else e)
    df = pd.concat(parts).reset_index(drop=True); st = cusum_max(M.residuals(pipe.transform(df)[1]), df.unit.to_numpy())
    with open(out / "sensor_alerts_example.jsonl", "w", encoding="utf-8") as f:
        for u in us:
            idx = np.where(df.unit.to_numpy() == u)[0]
            for j, s in enumerate(sens):
                hit = np.where(st[idx, j] > lim)[0]
                if len(hit):
                    f.write(json.dumps(dict(engine=int(u), sensor=f"{s} ({C.SYM[s]})", first_alarm_flight=int(df.cycle.iloc[idx[hit[0]]]),
                                            type="sensor fault suspected", action="recalibrate or replace sensor; do not retrain the model")) + "\n")


def _plots(summ, per_sensor, out):
    c = C.COLORS; col = {"loo": c["grey"], "robust": c["blue"]}
    lab = {"loo": "leave-one-out twin", "robust": "robust majority model"}
    fig, ax = plt.subplots(2, len(FAULTS), figsize=(14, 6.2), sharey="row")
    for i, f in enumerate(FAULTS):
        for m in ("loo", "robust"):
            s = summ[(summ.method == m) & (summ.fault == f)]
            ax[0, i].plot(s.n_faulty, s.detected, "o-", color=col[m], label=lab[m])
            ax[1, i].plot(s.n_faulty, s.top_m_correct, "o-", color=col[m], label=lab[m])
        ax[0, i].set_title(f); ax[1, i].set_xlabel("faulty sensors at once"); ax[0, i].set_xticks(N_FAULTY); ax[1, i].set_xticks(N_FAULTY)
        ax[0, i].set_ylim(0, 1.05); ax[1, i].set_ylim(0, 1.05)
    ax[0, 0].set_ylabel("engines detected"); ax[1, 0].set_ylabel("faulty sensors named\nexactly (top-m)")
    ax[0, 0].legend(frameon=False, fontsize=9); fig.suptitle("Sensor-health monitor: detection and naming the faulty sensors", y=1.0)
    fig.tight_layout(); fig.savefig(out / "sensor_health_comparison.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    p = per_sensor.reset_index().pivot(index="faulty", columns="method", values="named")
    fig, ax = plt.subplots(figsize=(9, 4.2)); x = np.arange(len(p)); w = .4
    ax.bar(x - w / 2, p["loo"], w, color=col["loo"], label=lab["loo"]); ax.bar(x + w / 2, p["robust"], w, color=col["robust"], label=lab["robust"])
    ax.set_xticks(x, p.index, rotation=0); ax.set_ylim(0, 1.05); ax.set_ylabel("named correctly")
    ax.set_title("One sensor drifting (3 sd): is the right sensor named?"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "sensor_health_per_sensor.png", dpi=160); plt.close(fig)
