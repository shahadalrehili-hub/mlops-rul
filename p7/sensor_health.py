import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from . import config as C, data as D
from .attribution import Twin

FAULTS = ["drift_3sd", "drift_1sd", "stuck", "spikes"]
N_FAULTY = [1, 2, 3]
SEEDS = [0, 1, 2]
K_CUSUM = 0.5
MIN_AFTER = 40
FA_TARGET = 0.95


class Robust:
    def __init__(self, Z, k=2, c=4.685, iters=10):
        self.mu = Z.mean(0)
        self.B = np.linalg.svd(Z - self.mu, full_matrices=False)[2][:k].T
        self.c, self.iters = c, iters
        self.s = (Z - self.mu - self._fit(Z)).std(0)

    def _solve(self, X, w):
        B = self.B
        BtWB = np.einsum("ij,nj,jk->nik", B.T, w, B) + 1e-6 * np.eye(B.shape[1])
        BtWx = np.einsum("ij,nj->ni", B.T, w * X)
        return np.linalg.solve(BtWB, BtWx[..., None])[..., 0]

    def _fit(self, Z, mask=None):
        X = Z - self.mu
        B = self.B
        keep = np.ones_like(X) if mask is None else np.where(mask, 1e-6, 1.0)
        h = X @ B if mask is None else self._solve(X, keep)
        for _ in range(self.iters):
            r = X - h @ B.T
            s = getattr(self, "s", r.std(0) + 1e-9)
            u = r / (self.c * s)
            w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 1e-6) * keep
            h = self._solve(X, w)
        return h @ B.T

    def residuals(self, Z, mask=None):
        r = (Z - self.mu - self._fit(Z, mask)) / self.s
        return r if mask is None else np.where(mask, 0.0, r)


class LOO:
    def __init__(self, Z):
        self.t = Twin(Z)

    def residuals(self, Z):
        return self.t.residuals(Z)


def cusum_max(r, units):
    out = np.zeros_like(r)
    for u in np.unique(units):
        idx = np.where(units == u)[0]
        sp = np.zeros(r.shape[1])
        sn = np.zeros(r.shape[1])
        for i in idx:
            sp = np.maximum(0, sp + r[i] - K_CUSUM)
            sn = np.maximum(0, sn - r[i] - K_CUSUM)
            out[i] = np.maximum(sp, sn)
    return out


def inject(df, sensors, kind, onset, sd, rng):
    df = df.copy()
    n = len(df)
    t = np.arange(n) - onset
    on = t >= 0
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


def fold_pipe(df, sensors, alpha=C.EMA_ALPHA):
    p = D.Pipeline(df, alpha=alpha)
    p.sensors = list(sensors)
    p.scaler = D.Scaler(df, D.conditions(df, p.km), p.sensors)
    return p


def heldout_max(train, sensors, make, folds=5):
    units = train.unit.to_numpy()
    out = []
    for fit, cal in GroupKFold(folds).split(train, groups=units):
        fp = fold_pipe(train.iloc[fit], sensors)
        m = make(fp.transform(train.iloc[fit])[1])
        st = cusum_max(m.residuals(fp.transform(train.iloc[cal])[1]), units[cal])
        out += list(pd.DataFrame(st).groupby(units[cal]).max().max(axis=1).values)
    return out


def run(data_dir, out, pipe, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    train, test, rul = D.load(data_dir, "FD001")
    train, test = D.add_rul(train, test, rul)
    sens = pipe.sensors
    sym = [C.SYM[s] for s in sens]
    sm_tr = pipe.transform(train)[1]
    sd = train[sens].std()
    held = {"loo": heldout_max(train, sens, LOO), "robust": heldout_max(train, sens, Robust)}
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
                dfb = pd.concat(parts).reset_index(drop=True)
                ub = dfb.unit.to_numpy()
                smb = pipe.transform(dfb)[1]
                for mname, M in models.items():
                    st = cusum_max(M.residuals(smb), ub)
                    lim = limits[mname]
                    for u in units:
                        idx = np.where(ub == u)[0]
                        onset, bad = truth[u]
                        S = st[idx]
                        alarm = S > lim
                        any_t = np.where(alarm.any(1))[0]
                        pre = any_t[any_t < onset]
                        post = any_t[any_t >= onset]
                        hit = len(post) > 0 and len(pre) == 0
                        flagged = set(np.where(alarm[onset:].any(0))[0]) if hit else set()
                        top = set(np.argsort(-S[-1])[:m_f])
                        rows.append(dict(seed=sd_seed, fault=kind, n_faulty=m_f, method=mname, unit=u,
                                         false_alarm_before=len(pre) > 0, detected=hit,
                                         delay=(post[0] - onset) if hit else np.nan,
                                         recall=len(flagged & bad) / m_f if hit else 0.0,
                                         precision=len(flagged & bad) / len(flagged) if flagged else np.nan,
                                         all_found=bad <= flagged, top_m_correct=top == bad,
                                         faulty=",".join(sym[j] for j in sorted(bad))))
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "sensor_health_runs.csv", index=False)
    summ = (runs.groupby(["method", "fault", "n_faulty"])
            .agg(detected=("detected", "mean"), delay=("delay", "median"), all_faulty_flagged=("all_found", "mean"),
                 precision=("precision", "mean"), top_m_correct=("top_m_correct", "mean"),
                 false_alarm_before_onset=("false_alarm_before", "mean"), trials=("unit", "size")).round(3).reset_index())
    summ.to_csv(out / "sensor_health_summary.csv", index=False)
    fa_clean = {m: float((pd.DataFrame(stat_clean[m] > limits[m]).groupby(clean.unit.to_numpy()).any().any(axis=1)).mean())
                for m in models}
    one = runs[(runs.n_faulty == 1) & (runs.fault == "drift_3sd")]
    per_sensor = one.groupby(["method", "faulty"]).agg(detected=("detected", "mean"), named=("top_m_correct", "mean")).round(2)
    per_sensor.reset_index().to_csv(out / "sensor_health_per_sensor.csv", index=False)
    res = dict(limits=limits, clean_engines=len(units), false_alarm_rate_clean_test_engines=fa_clean,
               trials_per_cell=len(units) * len(SEEDS), fit="all 100 FD001 train engines", calibration=f"5-fold cross-fit on train engines (preprocessing refitted in each fold), limit = {FA_TARGET:.0%} quantile of held-out engines' max CUSUM",
               heldout_false_alarm_rate={m: float(np.mean(np.array(v) > limits[m])) for m, v in held.items()},
               note="detected = any alarm after onset; all_faulty_flagged = every faulty sensor named; precision = share of named sensors that are faulty; top_m_correct = the m sensors with the largest CUSUM at the end are exactly the faulty ones.")
    (out / "sensor_health.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    _alerts(models["robust"], pipe, clean, sens, sd, limits["robust"], out)
    _isolation_plot(models, limits, pipe, test, sd, out)
    return summ, res, per_sensor, models["robust"]


def _isolation_plot(models, limits, pipe, test, sd, out, top=400):
    u = test.groupby("unit").cycle.max().idxmax()
    e = test[test.unit == u].reset_index(drop=True)
    bad = inject(e, [C.FAULT_SENSOR], "drift_3sd", 0, sd, None)
    j = pipe.sensors.index(C.FAULT_SENSOR)
    sym = C.SYM[C.FAULT_SENSOR]
    zero = np.zeros(len(e), dtype=int)
    panels = [(e, "robust", "(a) Clean engine, robust PCA"), (bad, "robust", "(b) T50 drift, robust PCA"),
              (bad, "loo", "(c) T50 drift, ridge twin")]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (df, m, name) in zip(axs, panels):
        st = cusum_max(models[m].residuals(pipe.transform(df)[1]), zero)
        lim = limits[m]
        for i in range(st.shape[1]):
            if i != j:
                ax.plot(e.cycle, st[:, i], color=C.COLORS["grey"], lw=0.9)
        ax.plot(e.cycle, st[:, j], color=C.COLORS["purple"], lw=2.2)
        ax.axhline(lim, color="#2B2B2B", lw=1, ls="--")
        ax.text(e.cycle.iloc[-1], lim + 8, f"limit {lim:.0f}", ha="right", va="bottom", fontsize=9,
                bbox=dict(fc="white", ec="none", pad=1))
        ax.set_ylim(0, top)
        ax.set_title(name, fontsize=10.5, loc="left")
        ax.set_xlabel("flight")
    axs[0].set_ylabel("CUSUM of residual (per sensor)")
    axs[0].plot([], [], color=C.COLORS["purple"], lw=2.2, label=f"{sym} (faulty sensor in b, c)")
    axs[0].plot([], [], color=C.COLORS["grey"], lw=0.9, label="other sensors")
    axs[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "sensor_isolation.png", dpi=200)
    plt.close(fig)


def _alerts(M, pipe, clean, sens, sd, lim, out):
    rng = np.random.default_rng(7)
    us = list(clean.unit.unique()[:3])
    parts = []
    for u in us:
        e = clean[clean.unit == u].reset_index(drop=True)
        parts.append(inject(e, ["s4", "s11"], "drift_3sd", 60, sd, rng) if u != us[1] else e)
    df = pd.concat(parts).reset_index(drop=True)
    st = cusum_max(M.residuals(pipe.transform(df)[1]), df.unit.to_numpy())
    with open(out / "sensor_alerts_example.jsonl", "w", encoding="utf-8") as f:
        for u in us:
            idx = np.where(df.unit.to_numpy() == u)[0]
            for j, s in enumerate(sens):
                hit = np.where(st[idx, j] > lim)[0]
                if len(hit):
                    f.write(json.dumps(dict(engine=int(u), sensor=f"{s} ({C.SYM[s]})", first_alarm_flight=int(df.cycle.iloc[idx[hit[0]]]),
                                            type="sensor fault suspected", action="recalibrate or replace sensor; do not retrain the model")) + "\n")