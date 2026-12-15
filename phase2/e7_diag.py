import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import OUT, DATA
from p7 import data as D, sensor_health as SH, closed_loop as CL

QS = (2, 3, 4)


def lag1(x):
    x = x - x.mean()
    d = (x[:-1] ** 2).sum()
    return float((x[1:] * x[:-1]).sum() / d) if d > 0 and len(x) > 2 else np.nan


def longest_run(sign):
    best = cur = 0
    prev = 0
    for s in sign:
        cur = cur + 1 if s == prev and s != 0 else (1 if s != 0 else 0)
        prev = s
        best = max(best, cur)
    return best


def engines(train, label, sensors, q):
    units = train.unit.to_numpy()
    out = []
    for fit, cal in GroupKFold(5).split(train, groups=units):
        fp = SH.fold_pipe(train.iloc[fit], sensors)
        m = SH.Robust(fp.transform(train.iloc[fit])[1], k=q)
        part = train.iloc[cal].reset_index(drop=True)
        r = m.residuals(fp.transform(part)[1])
        cs = SH.cusum_max(r, part.unit.to_numpy())
        for u in np.unique(part.unit):
            idx = np.where(part.unit.to_numpy() == u)[0]
            ru, cu = r[idx], cs[idx]
            i, j = np.unravel_index(np.argmax(cu), cu.shape)
            x = ru[:, j]
            sgn = np.sign(x)
            dom = np.sign(x.mean())
            out.append(dict(world=label, q=q, unit=int(u), source=label if u >= 1000 or label == "FD001 alone" else "FD001",
                            flights=len(idx), cusum_max=float(cu[i, j]), sensor_at_max=sensors[j],
                            life_fraction_at_max=float((i + 1) / len(idx)), rul_at_max=float(part.RUL.iloc[idx[i]]),
                            max_abs_mean_residual=float(np.abs(ru.mean(0)).max()),
                            mean_residual_max_sensor=float(x.mean()),
                            mean_residual_max_sensor_last_quarter=float(x[int(0.75 * len(x)):].mean()),
                            mean_residual_max_sensor_first_half=float(x[:len(x) // 2].mean()),
                            lag1_max_sensor=lag1(x), lag1_all_sensors=float(np.nanmean([lag1(ru[:, k]) for k in range(ru.shape[1])])),
                            share_same_sign=float((sgn == dom).mean()), longest_same_sign_run=longest_run(sgn)))
    return out


def main():
    trains = {fd: D.load(DATA, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    trains = {fd: D.add_rul(tr, te, rul)[0] for fd, (tr, te, rul) in trains.items()}
    old = CL.Monitor(trains["FD001"])
    sensors = old.pipe.sensors
    rows = []
    for q in QS:
        rows += engines(trains["FD001"], "FD001 alone", sensors, q)
    for fd in ("FD002", "FD003", "FD004"):
        new = CL.joined(trains["FD001"], trains[fd])
        for q in QS:
            rows += engines(new, fd, sensors, q)
        print(fd, "done", flush=True)
    d = pd.DataFrame(rows)
    out = OUT / "E7"
    d.to_csv(out / "diag_heldout_engines.csv", index=False)
    g = d.groupby(["world", "q", "source"])
    s = g.agg(engines=("unit", "size"), cusum_max_median=("cusum_max", "median"),
              cusum_max_q95=("cusum_max", lambda x: float(np.quantile(x, 0.95))),
              life_fraction_at_max_median=("life_fraction_at_max", "median"),
              rul_at_max_median=("rul_at_max", "median"),
              max_abs_mean_residual_median=("max_abs_mean_residual", "median"),
              lag1_max_sensor_median=("lag1_max_sensor", "median"), lag1_all_median=("lag1_all_sensors", "median"),
              share_same_sign_median=("share_same_sign", "median"),
              longest_same_sign_run_median=("longest_same_sign_run", "median"),
              last_quarter_mean_residual_median=("mean_residual_max_sensor_last_quarter", lambda x: float(np.median(np.abs(x)))),
              first_half_mean_residual_median=("mean_residual_max_sensor_first_half", lambda x: float(np.median(np.abs(x))))
              ).reset_index()
    corr = g.apply(lambda x: pd.Series(dict(
        spearman_flights_vs_cusum_max=float(x[["flights", "cusum_max"]].corr(method="spearman").iloc[0, 1])))).reset_index()
    s = s.merge(corr, on=["world", "q", "source"])
    s.to_csv(out / "diag_summary.csv", index=False)
    top = (d.groupby(["world", "q", "source"]).sensor_at_max.agg(lambda x: ", ".join(f"{k} {v}" for k, v in x.value_counts().head(3).items()))
           .reset_index().rename(columns={"sensor_at_max": "most_frequent_sensor_at_max"}))
    top.to_csv(out / "diag_sensor_at_max.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(2).to_string(index=False))
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
