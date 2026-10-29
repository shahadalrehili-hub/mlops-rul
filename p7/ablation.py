"""Sensitivity of the base model to the EMA smoothing factor (the one setting without a paper behind it).

alpha = 1.0 means no smoothing; smaller alpha = stronger smoothing. LightGBM, same features, same
engine-level split, 3 seeds. The value is chosen on the test-like VALIDATION RMSE only (validation engines
cut at random flights and scored at the cut, as the NASA test set is); the FD001 test RMSE is reported
for information and is not used to choose.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C, data as D, models as M

ALPHAS = [1.0, 0.5, 0.3, 0.2, 0.1]


def run(data_dir, out, seeds=3):
    out.mkdir(parents=True, exist_ok=True)
    train, test, rul = D.load(data_dir, "FD001"); train, test = D.add_rul(train, test, rul)
    rows = []
    for a in ALPHAS:
        pipe = D.Pipeline(train, alpha=a)
        X, y, g = D.training_set(pipe, train); Xt, yt, _ = D.last_windows(pipe, test)
        for seed in range(seeds):
            m = M.train_one(M.LGBM, X, y, g, seed)
            met, _ = M.evaluate(m, Xt, yt)
            rows.append(dict(alpha=a, seed=seed, val_rmse=m.val_rmse, val_rmse_all_flights=m.val_rmse_all,
                             test_rmse=met["rmse"], test_nasa=met["nasa"]))
    r = pd.DataFrame(rows); r.to_csv(out / "ema_alpha_runs.csv", index=False)
    s = r.groupby("alpha", sort=False).agg(val_mean=("val_rmse", "mean"), val_sd=("val_rmse", "std"),
                                           val_all_flights=("val_rmse_all_flights", "mean"),
                                           test_mean=("test_rmse", "mean"), test_sd=("test_rmse", "std"),
                                           nasa_mean=("test_nasa", "mean")).round(2).reset_index()
    s.to_csv(out / "ema_alpha_summary.csv", index=False)
    best = float(s.loc[s.val_mean.idxmin(), "alpha"]); used = s[s.alpha == C.MODEL_EMA_ALPHA].iloc[0]; b = s[s.alpha == best].iloc[0]
    res = dict(alphas=ALPHAS, used=C.MODEL_EMA_ALPHA, monitors=C.EMA_ALPHA, best_on_validation=best,
               used_val=float(used.val_mean), best_val=float(b.val_mean), gap_val=round(float(used.val_mean - b.val_mean), 2),
               seed_sd_val=round(float(s.val_sd.mean()), 2),
               note="alpha=1.0 is no smoothing. Chosen on validation RMSE; test shown for information only.")
    (out / "ema_alpha.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    c = C.COLORS; x = np.arange(len(s)); lab = ["none (1.0)" if a == 1.0 else str(a) for a in s.alpha]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.errorbar(x - .08, s.val_mean, s.val_sd, fmt="o-", color=c["navy"], capsize=4, label="test-like validation RMSE (used to choose)")
    ax.errorbar(x + .08, s.test_mean, s.test_sd, fmt="s--", color=c["orange"], capsize=4, label="FD001 test RMSE (information)")
    ax.set_xticks(x, lab); ax.set_xlabel("EMA smoothing factor alpha (smaller = smoother)"); ax.set_ylabel("RMSE (flights)")
    ax.set_title("LightGBM: effect of the smoothing factor (mean ± sd over 3 seeds)"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "ema_alpha.png", dpi=160); plt.close(fig)
    return s, res
