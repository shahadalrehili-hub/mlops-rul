import json
import pandas as pd
from . import config as C, data as D, models as M

ALPHAS = [1.0, 0.5, 0.3, 0.2, 0.1]


def run(data_dir, out, seeds=3):
    out.mkdir(parents=True, exist_ok=True)
    train, test, rul = D.load(data_dir, "FD001")
    train, test = D.add_rul(train, test, rul)
    rows = []
    for a in ALPHAS:
        for seed in range(seeds):
            pipe = M.leak_free_pipeline(train, seed, a)
            X, y, g = D.training_set(pipe, train)
            Xt, yt, _ = D.last_windows(pipe, test)
            m = M.train_one(M.LGBM, X, y, g, seed)
            met, _ = M.evaluate(m, Xt, yt)
            rows.append(dict(alpha=a, seed=seed, val_rmse=m.val_rmse, val_rmse_all_flights=m.val_rmse_all,
                             test_rmse=met["rmse"], test_nasa=met["nasa"]))
    r = pd.DataFrame(rows)
    r.to_csv(out / "ema_alpha_runs.csv", index=False)
    s = r.groupby("alpha", sort=False).agg(val_mean=("val_rmse", "mean"), val_sd=("val_rmse", "std"),
                                           val_all_flights=("val_rmse_all_flights", "mean"),
                                           test_mean=("test_rmse", "mean"), test_sd=("test_rmse", "std"),
                                           nasa_mean=("test_nasa", "mean")).round(2).reset_index()
    s.to_csv(out / "ema_alpha_summary.csv", index=False)
    best = float(s.loc[s.val_mean.idxmin(), "alpha"])
    used = s[s.alpha == C.MODEL_EMA_ALPHA].iloc[0]
    b = s[s.alpha == best].iloc[0]
    res = dict(alphas=ALPHAS, used=C.MODEL_EMA_ALPHA, monitors=C.EMA_ALPHA, best_on_validation=best,
               used_val=float(used.val_mean), best_val=float(b.val_mean), gap_val=round(float(used.val_mean - b.val_mean), 2),
               seed_sd_val=round(float(s.val_sd.mean()), 2),
               note="alpha=1.0 is no smoothing. Chosen on validation RMSE; test shown for information only.")
    (out / "ema_alpha.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return s, res

def cycle_run(data_dir, out, model_name, seeds=3):
    out.mkdir(parents=True, exist_ok=True)
    cls = M.TREE_MODELS.get(model_name, M.LGBM)
    train, test, rul = D.load(data_dir, "FD001")
    train, test = D.add_rul(train, test, rul)
    full = train.groupby("unit").cumcount().to_numpy() >= C.WINDOW - 1
    last = (test.groupby("unit").cycle.transform("max") == test.cycle).to_numpy()
    rows = []
    for seed in range(seeds):
        y, g = train.RUL_capped.to_numpy()[full], train.unit.to_numpy()[full]
        yt = test.RUL.to_numpy()[last]
        for name, cyc in (("sensors only", False), ("sensors + cycle (deployed)", True)):
            pipe = M.leak_free_pipeline(train, seed, C.MODEL_EMA_ALPHA, cycle=cyc)
            Xtr, Xte = pipe.transform(train)[0], pipe.transform(test)[0]
            m = M.train_one(cls, Xtr[full], y, g, seed)
            met, _ = M.evaluate(m, Xte[last], yt)
            rows.append(dict(features=name, model=cls.name, seed=seed, val_rmse=m.val_rmse, test_rmse=met["rmse"],
                             test_r2=met["r2"], test_nasa=met["nasa"]))
    r = pd.DataFrame(rows)
    r.to_csv(out / "cycle_feature_runs.csv", index=False)
    s = (r.groupby("features", sort=False).agg(val_mean=("val_rmse", "mean"), val_sd=("val_rmse", "std"),
                                               test_mean=("test_rmse", "mean"), test_sd=("test_rmse", "std"),
                                               r2_mean=("test_r2", "mean"), nasa_mean=("test_nasa", "mean"))
         .round(3).reset_index())
    s.to_csv(out / "cycle_feature_summary.csv", index=False)
    return s