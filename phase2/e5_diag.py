import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import C, DE, _js
from decide import Flex
import __main__
from e5 import SENSORS, D_OUT, Adapter, ordered, smooth, stream, cache, faults, sha
from p7 import sensor_health as SH

BLUE, GREY, INK, INK2 = "#257de0", "#b8b8b8", "#191919", "#666666"
HEALTH = ["DETA024", "CW024", "DETA120", "CW120", "DETA026", "CW026", "DETA040", "CW040", "DETA044", "CW044"]


def load_fit():
    __main__.Adapter = Adapter
    fitted = joblib.load(D_OUT / "e5_fit.joblib")
    info = json.loads((D_OUT / "e5_fit.json").read_text(encoding="utf-8"))
    if sha(D_OUT / "e5_fit.joblib") != info["fit_sha256"]:
        raise SystemExit("fit file changed")
    return fitted


def run(df, ad, rob, dec):
    sm = smooth(ad, df)
    st = stream(df, sm, "")
    F, res = dec.flags(st, with_residuals=True)
    cs = SH.cusum_max(res, df.engine_id.to_numpy())
    return sm, st, F, res, cs


def with_truth(df, sensors):
    t = df.copy()
    for s in sensors:
        t[f"{s}_obs"] = t[f"{s}_truth"]
    return t


def lag1(x):
    x = x - x.mean()
    d = (x[:-1] ** 2).sum()
    return float((x[1:] * x[:-1]).sum() / d) if d > 0 else np.nan


def drift_engines(bench, ad, rob, dec, L):
    df = ordered(pd.read_parquet(bench / "DS03" / "parquet" / "test.parquet"))
    eng = faults(bench, "DS03")
    sm, st, F, res, cs = run(df, ad, rob, dec)
    c = cache(st, F, res, eng, "sensor_DS03")
    ev = Flex(SENSORS).events(c, 10 ** 9)
    recal = {int(e["engine"]): e for e in ev if e["action"] == "RECALIBRATE"}
    saved = pd.read_csv(D_OUT / "alerts.csv", keep_default_na=False)
    saved = saved[saved.split == "DS03"]
    same = sorted(recal) == sorted(saved.unit.astype(int).tolist())
    df_cf = df.copy()
    units = df.engine_id.to_numpy()
    rows, traces = [], {}
    for _, r in eng[eng.kinds == "drift"].iterrows():
        u, s, o = int(r.unit), r.faulty_sensors, int(r.onset)
        j = SENSORS.index(s)
        idx = np.where(units == u)[0]
        n = len(idx)
        g = (df[f"{s}_obs"].to_numpy() - df[f"{s}_truth"].to_numpy())[idx]
        fault = np.where(np.arange(n) >= o, g - g[:o].mean(), 0.0)
        df_cf.loc[idx, f"{s}_obs"] = df.loc[idx, f"{s}_obs"].to_numpy() - fault
        traces[u] = (idx, j, o)
        rows.append(dict(unit=u, sensor=s, onset=o, flights=n, fault_last20_raw=float(fault[-20:].mean()),
                         fault_last20_std=float(fault[-20:].mean() / ad.sd[j])))
    sm_cf, st_cf, F_cf, res_cf, cs_cf = run(df_cf, ad, rob, dec)
    lev = np.diag(rob.B @ rob.B.T)
    out = []
    for row in rows:
        u = row["unit"]
        idx, j, o = traces[u]
        post = idx[o:]
        n = len(idx)
        flag_j = np.where(F[post, j])[0]
        first_flag = int(flag_j[0] + o) if len(flag_j) else None
        nflags_end = int(F[idx[-1]].sum())
        a = recal.get(u)
        mx = float(cs[post, j].max())
        mx_cf = float(cs_cf[post, j].max())
        d_in = sm[post[-30:], j] - sm_cf[post[-30:], j]
        d_res = (res[post[-30:], j] - res_cf[post[-30:], j]) * rob.s[j]
        kept = float(d_res.mean() / d_in.mean()) if abs(d_in.mean()) > 1e-9 else np.nan
        if a is not None:
            reason = "RECALIBRATE"
        elif mx <= L:
            reason = "faulty sensor never above L"
        elif first_flag is not None and n - first_flag < DE.H + 1:
            reason = "flagged, record ended before 21 flights"
        else:
            reason = "flagged, other condition not met"
        out.append(dict(row, reason=reason, max_cusum_faulty_after_onset=mx, ratio_to_L=mx / L,
                        max_cusum_faulty_without_fault=mx_cf, max_cusum_faulty_before_onset=float(cs[idx[:o], j].max()),
                        first_flag_flight=first_flag, flights_after_first_flag=(n - first_flag) if first_flag is not None else None,
                        flags_at_end=nflags_end, alert_flight=(a["step"] if a else None),
                        alert_named=",".join(x.split(" ")[0] for x in a["sensors"]) if a else "",
                        residual_mean_last30=float(res[post[-30:], j].mean()),
                        residual_mean_last30_without_fault=float(res_cf[post[-30:], j].mean()),
                        fault_in_residual_units_last30=float(d_in.mean() / rob.s[j]),
                        share_of_fault_kept_in_residual=kept, leverage=float(lev[j]),
                        healthy_sensor_max_cusum=float(np.delete(cs[post], j, axis=1).max())))
    return pd.DataFrame(out), dict(df=df, sm=sm, res=res, cs=cs, F=F, recal=recal), same, lev


def calibration(bench, ad, rob, dec):
    va = ordered(pd.read_parquet(bench / "DS02" / "parquet" / "val.parquet"))
    tr = ordered(pd.read_parquet(bench / "DS02" / "parquet" / "train.parquet"))
    sm, st, F, res, cs = run(va, ad, rob, dec)
    sm_t, _, _, res_t, cs_t = run(with_truth(va, SENSORS), ad, rob, dec)
    units = va.engine_id.to_numpy()
    rows = []
    for u in np.unique(units):
        idx = np.where(units == u)[0]
        n = len(idx)
        c = cs[idx]
        i, j = np.unravel_index(np.argmax(c), c.shape)
        x = res[idx, j]
        hi = va[HEALTH].to_numpy(float)[idx]
        Xh = np.c_[np.ones(n), hi - hi[0]]
        b = np.linalg.lstsq(Xh, x, rcond=None)[0]
        r2_health = 1 - ((x - Xh @ b) ** 2).sum() / ((x - x.mean()) ** 2).sum()
        Xc = np.c_[np.ones(n), np.arange(n)]
        bc = np.linalg.lstsq(Xc, x, rcond=None)[0]
        r2_trend = 1 - ((x - Xc @ bc) ** 2).sum() / ((x - x.mean()) ** 2).sum()
        rows.append(dict(unit=int(u), max_cusum=float(c.max()), sensor_at_max=SENSORS[j], flight_at_max=int(i + 1),
                         max_cusum_first50=float(cs[idx[:50]].max()),
                         max_cusum_clean_truth=float(cs_t[idx].max()),
                         residual_mean_first_half=float(x[: n // 2].mean()), residual_mean_last_quarter=float(x[3 * n // 4:].mean()),
                         lag1=lag1(x), share_same_sign=float((np.sign(x) == np.sign(x.mean())).mean()),
                         r2_linear_trend=float(r2_trend), r2_health_indices=float(r2_health)))
    cal = pd.DataFrame(rows)
    z = ad(va)
    Xc = ad._design(va)
    b = np.linalg.lstsq(Xc, z, rcond=None)[0]
    r2_cond = 1 - ((z - Xc @ b) ** 2).sum(0) / ((z - z.mean(0)) ** 2).sum(0)
    sm_tr = smooth(ad, tr)
    sv = np.linalg.svd(sm_tr - sm_tr.mean(0), compute_uv=False) ** 2
    trend = []
    for k, s in enumerate(SENSORS):
        cor = [np.corrcoef(np.arange(200), res[units == u, k])[0, 1] for u in np.unique(units)]
        trend.append(dict(sensor=s, mean_corr_residual_with_flight=float(np.mean(cor)),
                          share_engines_positive=float(np.mean(np.array(cor) > 0)),
                          adapter_residual_r2_on_conditions_val=float(r2_cond[k])))
    extra = dict(explained_variance_q2_train=float(sv[:2].sum() / sv.sum()),
                 explained_variance_q3_train=float(sv[:3].sum() / sv.sum()))
    return cal, pd.DataFrame(trend), extra, dict(df=va, res=res, cs=cs, F=F)


def figure(path, L, healthy, drift_d, ex_det, ex_miss, drift_tab):
    fig, axs = plt.subplots(3, 2, figsize=(12, 9.5), sharex=True)
    panels = [("Healthy engine (DS02 validation)", healthy, None), ("Drift detected (DS03 test)", drift_d, ex_det),
              ("Drift not detected (DS03 test)", drift_d, ex_miss)]
    for row, (title, d, ex) in enumerate(panels):
        units = d["df"].engine_id.to_numpy()
        if ex is None:
            mx = pd.Series(d["cs"].max(1)).groupby(units).max()
            u = int((mx - L).abs().idxmin())
            idx = np.where(units == u)[0]
            j = int(np.unravel_index(np.argmax(d["cs"][idx]), d["cs"][idx].shape)[1])
            o, alert, label = None, None, f"{SENSORS[j]} (largest CUSUM)"
            title = "Healthy engine closest to L (DS02 validation)"
        else:
            r = drift_tab.set_index("unit").loc[ex]
            u, o = ex, int(r.onset)
            idx = np.where(units == u)[0]
            j = SENSORS.index(r.sensor)
            alert = r.alert_flight
            label = f"{r.sensor} (faulty sensor)"
        x = np.arange(1, len(idx) + 1)
        for k in range(len(SENSORS)):
            if k != j:
                axs[row, 0].plot(x, d["res"][idx, k], color=GREY, lw=0.7)
                axs[row, 1].plot(x, d["cs"][idx, k], color=GREY, lw=0.7)
        axs[row, 0].plot(x, d["res"][idx, j], color=BLUE, lw=2, label=label)
        axs[row, 1].plot(x, d["cs"][idx, j], color=BLUE, lw=2, label=label)
        axs[row, 1].axhline(L, color=INK, lw=1, ls="--")
        axs[row, 1].text(4, L * 1.02, f"limit L = {L:.0f}", va="bottom", fontsize=9, color=INK)
        flag = np.where(d["F"][idx, j])[0]
        for ax in axs[row]:
            if o is not None:
                ax.axvline(o + 1, color=INK2, lw=1, ls=":")
                ax.text(o + 2, 0.04 if ax is axs[row, 0] else 0.62, "fault onset", fontsize=8.5, color=INK2,
                        transform=ax.get_xaxis_transform())
            if len(flag):
                ax.axvline(flag[0] + 1, color=INK2, lw=1, ls="-.")
            if alert is not None and not (isinstance(alert, float) and np.isnan(alert)):
                ax.axvline(int(alert) + 1, color=INK, lw=1.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        if len(flag):
            axs[row, 1].text(flag[0] - 2, 0.45, "first flag", fontsize=8.5, color=INK2, ha="right",
                             transform=axs[row, 1].get_xaxis_transform())
        if alert is not None and not (isinstance(alert, float) and np.isnan(alert)):
            axs[row, 1].text(int(alert) - 2, 0.85, "RECALIBRATE", fontsize=8.5, color=INK, ha="right",
                             transform=axs[row, 1].get_xaxis_transform())
        axs[row, 0].set_title(f"{title}: engine {u}, residuals", loc="left", fontsize=10)
        axs[row, 1].set_title("CUSUM per sensor", loc="left", fontsize=10)
        axs[row, 0].set_ylabel("residual (SD units)")
        axs[row, 1].set_ylabel("CUSUM")
        axs[row, 0].legend(frameon=False, fontsize=8.5, loc="upper left",
                           handles=[plt.Line2D([], [], color=BLUE, lw=2, label=label),
                                    plt.Line2D([], [], color=GREY, lw=0.7, label="other sensors")])
    for ax in axs[-1]:
        ax.set_xlabel("flight")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    a, _ = ap.parse_known_args()
    bench = Path(a.bench)
    C.SYM.update({s: s for s in SENSORS})
    fitted = load_fit()
    ad, rob, L = fitted["adapter"], fitted["rob"], fitted["L"]
    dec = DE.Decider(rob, L, SENSORS)
    tab, drift_d, same, lev = drift_engines(bench, ad, rob, dec, L)
    cal, trend, extra, healthy = calibration(bench, ad, rob, dec)
    tab.to_csv(D_OUT / "diag_drift_engines.csv", index=False)
    cal.to_csv(D_OUT / "diag_calibration_engines.csv", index=False)
    trend.to_csv(D_OUT / "diag_residual_trend_by_sensor.csv", index=False)
    det = tab[tab.reason == "RECALIBRATE"].sort_values("max_cusum_faulty_after_onset")
    miss = tab[tab.reason == "faulty sensor never above L"].sort_values("ratio_to_L")
    ex_det = int(det.unit.iloc[len(det) // 2])
    ex_miss = int(miss.unit.iloc[len(miss) // 2])
    figure(D_OUT / "diag_residual_cusum_examples.png", L, healthy, drift_d, ex_det, ex_miss, tab)
    summ = dict(recomputed_alerts_match_saved=same, L=L, engines=len(tab), reasons=tab.reason.value_counts().to_dict(),
                below_L_ratio_quantiles=tab[tab.reason == "faulty sensor never above L"].ratio_to_L.quantile([.25, .5, .75, 1]).round(3).to_dict(),
                share_kept_median=float(tab.share_of_fault_kept_in_residual.median()),
                leverage_by_sensor=dict(zip(SENSORS, np.round(lev, 3))),
                fault_residual_units_median=float(tab.fault_in_residual_units_last30.median()),
                example_detected=ex_det, example_missed=ex_miss, **extra,
                calibration=dict(max_cusum_median=float(cal.max_cusum.median()), max_cusum_clean_truth_median=float(cal.max_cusum_clean_truth.median()),
                                 max_cusum_first50_median=float(cal.max_cusum_first50.median()),
                                 flight_at_max_median=float(cal.flight_at_max.median()),
                                 lag1_median=float(cal.lag1.median()), r2_trend_median=float(cal.r2_linear_trend.median()),
                                 r2_health_median=float(cal.r2_health_indices.median()),
                                 sensor_at_max=cal.sensor_at_max.value_counts().to_dict()))
    (D_OUT / "diag_summary.json").write_text(json.dumps(summ, indent=2, default=_js), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(summ, indent=1, default=_js))
    cols = ["unit", "sensor", "onset", "reason", "max_cusum_faulty_after_onset", "ratio_to_L", "max_cusum_faulty_before_onset",
            "flights_after_first_flag", "fault_last20_std", "fault_in_residual_units_last30", "share_of_fault_kept_in_residual",
            "residual_mean_last30", "healthy_sensor_max_cusum"]
    print(tab[cols].round(2).sort_values("ratio_to_L").to_string(index=False))
    print(trend.round(3).to_string(index=False))
    print(cal.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
