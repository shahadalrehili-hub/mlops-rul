import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C, data as D, models as M

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

CANDIDATES = (M.LGBM, M.XGB, M.LSTM)


def load_tests(data_dir):
    train, test, rul = D.load(data_dir, "FD001")
    train, test = D.add_rul(train, test, rul)
    tests = {"FD001": test}
    for fd in ("FD002", "FD003", "FD004"):
        tr, te, r = D.load(data_dir, fd)
        tests[fd] = D.add_rul(tr, te, r)[1]
    return train, tests


def compare(train, tests, seeds):
    rows, phase_rows, keep = [], [], {}
    pipe0, tw0 = None, None
    for seed in range(seeds):
        pipe_s = M.leak_free_pipeline(train, seed, C.MODEL_EMA_ALPHA)
        X, y, g = D.training_set(pipe_s, train)
        test_windows = {fd: D.last_windows(pipe_s, df) for fd, df in tests.items()}
        if seed == 0:
            pipe0, tw0 = pipe_s, test_windows
        for cls in CANDIDATES:
            m = M.train_one(cls, X, y, g, seed)
            r = dict(model=cls.name, seed=seed, val_rmse=m.val_rmse, val_rmse_all_flights=m.val_rmse_all,
                     train_seconds=m.train_seconds, epochs=len(m.history) if m.history else None)
            for fd, (Xt, yt, _) in test_windows.items():
                met, p = M.evaluate(m, Xt, yt)
                r.update({f"{fd}_{k}": v for k, v in met.items()})
                if fd == "FD001":
                    phase_rows += [dict(model=cls.name, seed=seed, **e) for e in M.error_by_phase(p, yt)]
            rows.append(r)
            print(f"  {cls.name:8s} seed {seed}: val {m.val_rmse:.2f}  FD001 test {r['FD001_rmse']:.2f}  "
                  f"FD002 {r['FD002_rmse']:.1f}  FD003 {r['FD003_rmse']:.1f}  FD004 {r['FD004_rmse']:.1f}  "
                  f"({m.train_seconds:.1f}s)")
            if seed == 0:
                keep[cls.name] = m
    return pd.DataFrame(rows).sort_values(["model", "seed"]), pd.DataFrame(phase_rows), keep, pipe0, tw0


def deploy_chosen(chosen, train, tests, keep, pipe0):
    if chosen not in M.TREE_MODELS:
        return keep[chosen], pipe0, None, None, None, None

    dep, dep_pipe, cv, oof = M.deploy(M.TREE_MODELS[chosen], train, C.MODEL_EMA_ALPHA, seed=0)
    dep_test, dep_phase = {}, None
    for fd, df in tests.items():
        Xt, yt, _ = D.last_windows(dep_pipe, df)
        met, p = M.evaluate(dep, Xt, yt)
        dep_test[fd] = {k: round(v, 3) for k, v in met.items()}
        if fd == "FD001":
            dep_phase = M.error_by_phase(p, yt)
    print(f"  deployed {chosen}: {cv['folds']}-fold CV {cv['cv_rmse_mean']:.2f} ± {cv['cv_rmse_sd']:.2f}, "
          f"{cv['n_trees']} trees, all engines -> FD001 test {dep_test['FD001']['rmse']:.2f}")
    return dep, dep_pipe, cv, oof, dep_test, dep_phase


def run(data_dir, out, seeds=3):
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    train, tests = load_tests(data_dir)

    runs, ph, keep, pipe0, tw0 = compare(train, tests, seeds)
    runs.to_csv(out / "model_runs.csv", index=False)
    ph.to_csv(out / "error_by_phase_runs.csv", index=False)
    phase = (ph.groupby(["model", "phase"], sort=False)
             .agg(engines=("engines", "first"), rmse=("rmse", "mean"), mae=("mae", "mean"), bias=("bias", "mean"))
             .round(2).reset_index())
    phase.to_csv(out / "error_by_phase.csv", index=False)

    summ = runs.drop(columns="seed").groupby("model").agg(["mean", "std"]).round(3)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(out / "model_summary.csv")
    chosen = summ["val_rmse_mean"].idxmin()

    dep, dep_pipe, cv, oof, dep_test, dep_phase = deploy_chosen(chosen, train, tests, keep, pipe0)

    models_dir = out / "models"
    M.save_deployed(dep, dep_pipe, models_dir)
    compare_dir = models_dir / "compare"
    compare_dir.mkdir(exist_ok=True)
    for name, m in keep.items():
        m.save(compare_dir / f"{name.lower()}_seed0")

    names = ", ".join(c.name for c in CANDIDATES)
    card = dict(chosen_model=chosen,
                rule="lowest mean test-like validation RMSE over seeds: validation engines cut at 20 random flights "
                     "each, scored at the cut (test set not used to choose)",
                comparison=f"{names}, {seeds} seeds, 80/20 split by engine, preprocessing fitted on the training "
                           "engines only",
                deployed=dict(recipe="k-fold cross-validation by engine, then one model on ALL training engines "
                                     "with the mean number of trees; seed 0",
                              cv=cv, test=dep_test, test_error_by_phase_FD001=dep_phase),
                sensors=dep_pipe.sensors, cycle_feature=C.USE_CYCLE, window=C.WINDOW, rul_cap=C.RUL_CAP, ema_alpha=C.MODEL_EMA_ALPHA,
                seeds=seeds, summary=json.loads(summ.to_json(orient="index")))
    (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")

    _plots(keep, tests["FD001"], pipe0, out)
    return dep, dep_pipe, chosen, summ, phase, dict(cv=cv, test=dep_test, phase=dep_phase, oof_abs_err=oof)


def _plots(keep, test1, pipe, out):
    c = C.COLORS
    col = {"LightGBM": c["orange"], "XGBoost": c["red"], "LSTM": c["blue"]}
    W, _ = pipe.transform(test1)
    pick = test1.groupby("unit").cycle.max().sort_values().index[[25, 50, 75, 99]]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, u in zip(axes, pick):
        mk = (test1.unit == u).to_numpy()
        ax.plot(test1.cycle[mk], np.minimum(test1.RUL[mk], C.RUL_CAP), color=c["navy"], lw=2.5, label="true")
        for name, m in keep.items():
            ax.plot(test1.cycle[mk], m.predict(W[mk]), color=col[name], lw=1.4, label=name)
        ax.set_title(f"test engine {u}")
        ax.set_xlabel("flight")
    axes[0].set_ylabel("remaining flights")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Predictions at every flight of four test engines")
    fig.tight_layout()
    fig.savefig(out / "trajectories_FD001.png", dpi=160)
    plt.close(fig)