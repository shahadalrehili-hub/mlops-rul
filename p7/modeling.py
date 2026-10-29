"""Train LightGBM and LSTM on FD001, evaluate on the FD001 test set (and, unchanged, on FD002/FD003 test
sets to show what drift does to a deployed model), choose the base model on validation RMSE."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C, data as D, models as M

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def run(data_dir, out, seeds=3):
    out.mkdir(parents=True, exist_ok=True); (out / "models").mkdir(exist_ok=True)
    train, test, rul = D.load(data_dir, "FD001")
    train, test = D.add_rul(train, test, rul)
    pipe = D.Pipeline(train, alpha=C.MODEL_EMA_ALPHA)       # the model's own smoothing (see config)
    X, y, g = D.training_set(pipe, train)
    tests = {"FD001": test}
    for fd in ("FD002", "FD003"):
        tr2, te2, r2 = D.load(data_dir, fd)
        tests[fd] = D.add_rul(tr2, te2, r2)[1]
    test_windows = {fd: D.last_windows(pipe, df) for fd, df in tests.items()}

    rows, keep = [], {}
    for cls in (M.LGBM, M.LSTM):
        for seed in range(seeds):
            m = M.train_one(cls, X, y, g, seed)
            r = dict(model=cls.name, seed=seed, val_rmse=m.val_rmse, val_rmse_all_flights=m.val_rmse_all, train_seconds=m.train_seconds,
                     epochs=len(m.history) if m.history else None)
            for fd, (Xt, yt, _) in test_windows.items():
                met, _ = M.evaluate(m, Xt, yt)
                r.update({f"{fd}_{k}": v for k, v in met.items()})
            rows.append(r)
            print(f"  {cls.name:8s} seed {seed}: val {m.val_rmse:.2f}  FD001 test {r['FD001_rmse']:.2f}  "
                  f"FD002 {r['FD002_rmse']:.1f}  FD003 {r['FD003_rmse']:.1f}  ({m.train_seconds:.1f}s)")
            if seed == 0:
                keep[cls.name] = m
    runs = pd.DataFrame(rows); runs.to_csv(out / "model_runs.csv", index=False)
    summ = runs.drop(columns="seed").groupby("model").agg(["mean", "std"]).round(3)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]; summ.to_csv(out / "model_summary.csv")
    chosen = summ["val_rmse_mean"].idxmin()

    # save both seed-0 models and the fitted pipeline for the pipeline owner
    for name, m in keep.items():
        m.save(out / "models" / f"{name.lower()}_FD001_seed0")
    joblib.dump(pipe, out / "models" / "pipeline_FD001.joblib")
    card = dict(chosen_model=chosen, rule="lowest mean test-like validation RMSE over seeds: validation engines cut at 20 random flights each, scored at the cut (test set not used to choose)",
                trained_on="FD001 train, 80% of engines; 20% validation engines, split by engine",
                sensors=pipe.sensors, window=C.WINDOW, rul_cap=C.RUL_CAP, ema_alpha=C.MODEL_EMA_ALPHA, seeds=seeds,
                summary=json.loads(summ.to_json(orient="index")))
    (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    _plots(keep, test_windows, tests["FD001"], pipe, runs, out)
    return keep[chosen], pipe, chosen, summ


def _plots(keep, test_windows, test1, pipe, runs, out):
    c = C.COLORS; col = {"LightGBM": c["orange"], "LSTM": c["blue"]}
    Xt, yt, units = test_windows["FD001"]; yc = np.minimum(yt, C.RUL_CAP); o = np.argsort(yc)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(yc[o], color=c["navy"], lw=2.5, label="true RUL (capped at 125)")
    for name, m in keep.items():
        ax.plot(m.predict(Xt)[o], "o", ms=4, color=col[name], alpha=.8, label=f"{name} prediction")
    ax.set_xlabel("test engine (sorted by true RUL)"); ax.set_ylabel("remaining flights")
    ax.set_title("FD001 test set: prediction at each engine's last observed flight"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "pred_vs_true_FD001.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, m in keep.items():
        ax.hist(m.predict(Xt) - yc, bins=25, alpha=.55, color=col[name], label=name)
    ax.axvline(0, color=c["navy"], lw=1); ax.set_xlabel("error = predicted - true (flights); right of 0 = too late")
    ax.set_ylabel("test engines"); ax.legend(frameon=False); ax.set_title("FD001 test errors")
    fig.tight_layout(); fig.savefig(out / "error_hist_FD001.png", dpi=160); plt.close(fig)

    W, _ = pipe.transform(test1)
    pick = test1.groupby("unit").cycle.max().sort_values().index[[25, 50, 75, 99]]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, u in zip(axes, pick):
        mk = (test1.unit == u).to_numpy()
        ax.plot(test1.cycle[mk], np.minimum(test1.RUL[mk], C.RUL_CAP), color=c["navy"], lw=2.5, label="true")
        for name, m in keep.items():
            ax.plot(test1.cycle[mk], m.predict(W[mk]), color=col[name], lw=1.4, label=name)
        ax.set_title(f"test engine {u}"); ax.set_xlabel("flight")
    axes[0].set_ylabel("remaining flights"); axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Predictions at every flight of four test engines"); fig.tight_layout()
    fig.savefig(out / "trajectories_FD001.png", dpi=160); plt.close(fig)

    if "LSTM" in keep and keep["LSTM"].history:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.plot(keep["LSTM"].history, color=c["blue"]); ax.set_xlabel("epoch"); ax.set_ylabel("validation RMSE")
        ax.set_title("LSTM training (early stopping)"); fig.tight_layout(); fig.savefig(out / "lstm_training.png", dpi=160); plt.close(fig)

    lg = keep["LightGBM"].m
    imp = pd.Series(lg.booster_.feature_importance("gain"), index=D.feature_names(pipe.sensors)).nlargest(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([f"{n.split('_')[0]} {C.SYM[n.split('_')[0]]} {n.split('_')[1]}" for n in imp.index], imp.values, color=c["orange"])
    ax.set_xlabel("total gain"); ax.set_title("LightGBM: 15 most useful features"); fig.tight_layout()
    fig.savefig(out / "lgbm_importance.png", dpi=160); plt.close(fig)

    m = runs.groupby("model")[[f"{fd}_rmse" for fd in ("FD001", "FD003", "FD002")]].mean()
    fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(3); w = .38
    for i, name in enumerate(m.index):
        ax.bar(x + (i - .5) * w, m.loc[name].values, w, color=col[name], label=name)
    ax.set_xticks(x, ["FD001\n(trained here)", "FD003\n(new fault mode)", "FD002\n(new conditions)"])
    ax.set_ylabel("test RMSE (flights)"); ax.set_title("The FD001 model, unchanged, on other subsets")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out / "rmse_across_subsets.png", dpi=160); plt.close(fig)
