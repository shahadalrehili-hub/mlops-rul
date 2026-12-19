import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
from p7 import config as C, data as D, models as M, sensor_health as SH
from p7.decision import K, H

CHANGES = {"conditions": "New conditions (FD002)", "fault_mode": "New fault mode (FD003)", "conditions_fault": "Both (FD004)"}
TEAL, GREY, LIGHT, NAVY, AMBER, VIOLET = "#0e7c86", "#8f9aa6", "#cdd4dc", "#1f3a68", "#c2410c", "#6b3fa0"
DPI = 300


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw", help="folder with train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt")
    ap.add_argument("--results", default="results")
    return ap.parse_args()


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#5b6573"})


def load_fd001(data):
    train, test, rul = D.load(Path(data), "FD001")
    return D.add_rul(train, test, rul)


def comparison_models(folder, n_features):
    import lightgbm as lgb
    import torch
    import torch.nn as nn

    lg = M.LGBM()
    booster = lgb.Booster(model_file=str(folder / "lightgbm_seed0.txt"))
    lg.m = type("Booster", (), {"predict": staticmethod(booster.predict)})()
    xg = M.XGB()
    import xgboost as xgb
    xg.m = xgb.XGBRegressor()
    xg.m.load_model(str(folder / "xgboost_seed0.json"))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.l = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.2)
            s.h = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(s, x):
            return s.h(s.l(x)[0][:, -1]).squeeze(1)

    ls = M.LSTM()
    ls.dev = "cpu"
    ls.net = Net()
    ls.net.load_state_dict(torch.load(folder / "lstm_seed0.pt", map_location="cpu"))
    return {"LightGBM": lg, "XGBoost": xg, "LSTM": ls}


def figure_trajectories(data, res, out, numbers):
    train, test = load_fd001(data)
    pipe = M.leak_free_pipeline(train, 0, C.MODEL_EMA_ALPHA)
    W, _ = pipe.transform(test)
    models = comparison_models(res / "02_models" / "models" / "compare", W.shape[2])
    pred = {n: m.predict(W) for n, m in models.items()}
    truth = np.minimum(test.RUL.to_numpy(), C.RUL_CAP)
    last = (test.groupby("unit").cycle.transform("max") == test.cycle).to_numpy()
    for n, p in pred.items():
        numbers.append((f"Figure 2: {n} seed-0 test RMSE", round(float(np.sqrt(np.mean((p[last] - truth[last]) ** 2))), 2)))
    pick = test.groupby("unit").cycle.max().sort_values().index[[25, 50, 75, 99]]
    colour = {"LightGBM": TEAL, "XGBoost": AMBER, "LSTM": "#8f6bbf"}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
    for ax, u in zip(axes, pick):
        mk = (test.unit == u).to_numpy()
        ax.plot(test.cycle[mk], truth[mk], color="#1f2937", lw=2, label=f"True RUL (capped at {C.RUL_CAP})")
        for n in models:
            ax.plot(test.cycle[mk], pred[n][mk], color=colour[n], lw=1.1, label=n)
        ax.set_title(f"Test engine {u}", fontsize=8.5, loc="left")
        ax.set_xlabel("Flight")
        ax.grid(axis="y", color="#e6e9ed", lw=0.6)
    axes[0].set_ylabel("Remaining flights")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.8)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / "Figure2_rul_trajectories.png", dpi=DPI)
    plt.close(fig)
    numbers.append(("Figure 2: engines shown", ", ".join(str(u) for u in pick)))


def held_change_steps(F, rows):
    n = F.sum(1)
    unit, step = rows.unit.to_numpy(), rows.step.to_numpy()
    first = {}
    for u in np.unique(unit):
        idx = np.where(unit == u)[0]
        idx = idx[np.argsort(step[idx])]
        big = n[idx] > K
        held = [i for i in range(H, len(idx)) if big[i - H:i + 1].all()]
        if held:
            first[int(u)] = int(step[idx[held[0]]])
    return first


def fleet_timelines(cache, x):
    out = {}
    for sc in CHANGES:
        runs = []
        for p in sorted(cache.glob(f"*/{sc}_seed*.npz")):
            base = p.with_suffix("")
            F = np.load(p)["F"]
            rows = pd.read_csv(base.with_suffix(".rows.csv.gz"))
            eng = pd.read_csv(base.with_suffix(".engines.csv"))
            info = json.loads(base.with_suffix(".json").read_text())
            t0 = info["t0"]
            retrain = next(e["step"] for e in info["events"] if e["action"] == "RETRAIN")
            new = eng[eng.after.astype(bool)]
            changed = held_change_steps(F, rows)
            steps = np.array(sorted(changed.values()))
            runs.append(dict(
                entered=np.array([(new.entry_step <= t0 + s).sum() for s in x]),
                changed=np.array([(steps <= t0 + s).sum() for s in x]),
                retrain=retrain - t0,
                changed_at_retrain=int((steps <= retrain).sum()),
                entered_at_retrain=int((new.entry_step <= retrain).sum()),
                old_changed=sum(1 for u in changed if u not in set(new.unit))))
        out[sc] = runs
    return out


def figure_time_to_action(res, out, timelines, x, numbers):
    drift = pd.read_csv(res / "03_drift" / "drift_summary.csv")
    dec = pd.read_csv(res / "03_drift" / "decision_summary.csv").set_index("scenario")
    cal = drift[drift.setting == "calibrated"]

    def row(sc, det, lab):
        r = cal[(cal.scenario == sc) & (cal.detector == det) & (cal.labels == lab)].iloc[0]
        return float(r.detected_rate), float(r.delay_mean)

    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1], hspace=0.55, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    y, ticks, labels = 0.0, [], []
    for sc, title in CHANGES.items():
        ax.text(-118, y, title, fontsize=9, fontweight="bold", va="center", clip_on=False)
        y -= 1
        entries = [("RETRAIN (this paper)", 1.0, float(dec.loc[sc, "retrain_delay"])),
                   ("PSI on twin residuals", *row(sc, "PSI on residuals", "none needed")),
                   ("DDM, labels per engine", *row(sc, "DDM", "delayed, per engine")),
                   ("ADWIN, labels per engine", *row(sc, "ADWIN", "delayed, per engine"))]
        for name, rate, delay in entries:
            main = name.startswith("RETRAIN")
            if rate == 1.0:
                ax.barh(y, delay, height=0.64, color=TEAL if main else (GREY if "PSI" in name else LIGHT))
                ax.text(delay + 5, y, f"{delay:.0f}", va="center", fontsize=8.3, color="#111" if main else "#444")
            elif rate > 0:
                ax.text(6, y, f"fired in {round(rate * 10)} of 10 runs, after {delay:.0f} steps", va="center",
                        fontsize=8.3, style="italic", color="#555")
            else:
                ax.text(6, y, "never fired", va="center", fontsize=8.3, style="italic", color="#555")
            ticks.append(y)
            labels.append(name)
            y -= 1
        y -= 0.4
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8.3)
    for t, lab in zip(ax.get_yticklabels(), labels):
        if lab.startswith("RETRAIN"):
            t.set_fontweight("bold")
    ax.set_xlim(0, 540)
    ax.set_ylim(y + 0.6, 0.6)
    ax.set_xlabel("Steps from t₀ to the first action or alarm (mean of 10 test runs)")
    ax.grid(axis="x", color="#e6e9ed", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    top = max(max(np.mean([r["entered"] for r in v], 0)[-1], np.mean([r["changed"] for r in v], 0)[-1])
              for v in timelines.values()) * 1.08
    axs = []
    for i, (sc, title) in enumerate(CHANGES.items()):
        a = fig.add_subplot(gs[1, i], sharey=axs[0] if axs else None)
        axs.append(a)
        runs = timelines[sc]
        rt = np.mean([r["retrain"] for r in runs])
        a.fill_between(x, np.mean([r["entered"] for r in runs], 0), color=LIGHT, lw=0,
                       label="New engines that have entered service (cumulative)")
        a.plot(x, np.mean([r["changed"] for r in runs], 0), color=NAVY, lw=1.8,
               label="Engines with a held change (cumulative)")
        a.axvline(0, color="#5b6573", lw=0.8, ls=":")
        a.axvline(rt, color=AMBER, lw=1.6, label="Mean RETRAIN step")
        a.set_ylim(0, top)
        a.set_xlim(x[0], x[-1])
        a.text(rt + 4, top * 0.96, f"{rt:.0f}", color=AMBER, fontsize=8.5, va="top", fontweight="bold")
        a.set_title(title, fontsize=8.6, loc="left")
        a.set_xlabel("Steps after t₀", fontsize=8.5)
        a.grid(axis="y", color="#e6e9ed", lw=0.7)
        if i:
            plt.setp(a.get_yticklabels(), visible=False)
    axs[0].set_ylabel("Cumulative engines\n(mean of 10 runs)", fontsize=8.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.53, 0), columnspacing=1.5)
    fig.subplots_adjust(left=0.29, right=0.98, top=0.96, bottom=0.135)
    pos = [a.get_position() for a in axs]
    left, width = 0.09, (0.98 - 0.09 - 2 * 0.02) / 3
    for k, a in enumerate(axs):
        a.set_position([left + k * (width + 0.02), pos[k].y0, width, pos[k].height])
    fig.text(0.015, 0.975, "(a)", fontsize=10.5, fontweight="bold", va="top")
    fig.text(0.015, pos[0].y1 + 0.05, "(b)", fontsize=10.5, fontweight="bold", va="top")
    fig.savefig(out / "Figure3_process_change_response.png", dpi=DPI)
    plt.close(fig)

    for sc, runs in timelines.items():
        at = [r["changed_at_retrain"] for r in runs]
        numbers += [(f"Figure 3b {sc}: mean RETRAIN step after t0", round(float(np.mean([r['retrain'] for r in runs])), 1)),
                    (f"Figure 3b {sc}: held changes at RETRAIN per run", " ".join(map(str, at))),
                    (f"Figure 3b {sc}: runs with RETRAIN at the third held change", f"{sum(a == 3 for a in at)} of {len(at)}"),
                    (f"Figure 3b {sc}: mean held changes at RETRAIN", round(float(np.mean(at)), 1)),
                    (f"Figure 3b {sc}: mean new engines entered at RETRAIN", round(float(np.mean([r['entered_at_retrain'] for r in runs])), 1)),
                    (f"Figure 3b {sc}: FD001 engines with a held change", sum(r["old_changed"] for r in runs))]


def figure_false_alarms(res, out, numbers):
    s = pd.read_csv(res / "03_drift" / "drift_summary.csv")
    q = s[s.scenario == "none"].pivot_table(index=["detector", "labels"], columns="setting", values="alarms_total_mean")
    rows = [("PSI on sensors", ("PSI", "none needed")), ("PSI on twin residuals", ("PSI on residuals", "none needed")),
            ("DDM, immediate labels (oracle)", ("DDM", "immediate")), ("DDM, delayed labels pooled", ("DDM", "delayed")),
            ("DDM, delayed labels per engine", ("DDM", "delayed, per engine")),
            ("ADWIN, immediate labels (oracle)", ("ADWIN", "immediate")), ("ADWIN, delayed labels pooled", ("ADWIN", "delayed")),
            ("ADWIN, delayed labels per engine", ("ADWIN", "delayed, per engine"))]
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    y = np.arange(len(rows))[::-1].astype(float)
    for k, (name, key) in enumerate(rows):
        for setting, label, off, colour in (("library default", "Default settings", 0.19, "#9aa5b1"),
                                            ("calibrated", "Calibrated settings", -0.19, NAVY)):
            v = float(q.loc[key, setting])
            ax.barh(y[k] + off, v, height=0.36, color=colour, label=label if k == 0 else None)
            ax.annotate(f"{v:g}", (v, y[k] + off), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5)
            numbers.append((f"Figure 4: {name}, {label.lower()}", round(v, 1)))
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 600)
    ax.set_xticks([0, 1, 10, 100])
    ax.set_xticklabels(["0", "1", "10", "100"])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("False alarms per change-free stream, mean of ten test runs (symmetric log scale)")
    ax.grid(axis="x", color="#e6e9ed", lw=0.7)
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "Figure4_false_alarms.png", dpi=DPI)
    plt.close(fig)


def figure_cusum(data, res, out, numbers):
    train, test = load_fd001(data)
    pipe = D.Pipeline(train)
    sens = pipe.sensors
    j = sens.index(C.FAULT_SENSOR)
    sm = pipe.transform(train)[1]
    models = {"robust": SH.Robust(sm), "loo": SH.LOO(sm)}
    limits = json.loads((res / "05_sensor_health" / "sensor_health.json").read_text())["limits"]
    u = test.groupby("unit").cycle.max().idxmax()
    e = test[test.unit == u].reset_index(drop=True)
    bad = SH.inject(e, [C.FAULT_SENSOR], "drift_3sd", 0, train[sens].std(), None)
    zero = np.zeros(len(e), dtype=int)
    panels = [(e, "robust", "(a) Clean engine, robust model"), (bad, "robust", "(b) T50 drift, robust model"),
              (bad, "loo", "(c) T50 drift, ridge twin")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, (df, m, title) in zip(axs, panels):
        st = SH.cusum_max(models[m].residuals(pipe.transform(df)[1]), zero)
        lim = limits[m]
        for i in range(st.shape[1]):
            if i != j:
                ax.plot(e.cycle, st[:, i], color="#9aa5b1", lw=0.7)
        ax.plot(e.cycle, st[:, j], color=VIOLET, lw=1.8)
        ax.axhline(lim, color="#222", lw=0.8, ls="--")
        ax.text(e.cycle.iloc[-1], lim + 8, f"limit {lim:.0f}", ha="right", va="bottom", fontsize=7.5,
                bbox=dict(fc="white", ec="none", pad=0.5))
        ax.set_ylim(0, 400)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlabel("Flight")
        crossed = {C.SYM[sens[i]]: int(e.cycle[np.argmax(st[:, i] > lim)]) for i in range(len(sens)) if (st[:, i] > lim).any()}
        numbers.append((f"Figure 5 {title}: sensors above the limit (first flight)",
                        "; ".join(f"{k} {v}" for k, v in crossed.items()) or "none"))
    axs[0].set_ylabel("CUSUM of residual (per sensor)")
    axs[0].plot([], [], color=VIOLET, lw=1.8, label="T50 (faulty sensor in b, c)")
    axs[0].plot([], [], color="#9aa5b1", lw=0.7, label="Other sensors")
    axs[0].legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "Figure5_cusum_engine.png", dpi=DPI)
    plt.close(fig)
    numbers.append(("Figure 5: engine", int(u)))


def main():
    a = parse_args()
    res = Path(a.results)
    cache = res / "08_phase2" / "cache" / "main"
    if not any(cache.glob("*/conditions_seed*.npz")):
        raise SystemExit(f"no cached runs in {cache}; run phase2/reproduce.py first")
    out = res / "09_paper_figures"
    out.mkdir(parents=True, exist_ok=True)
    style()
    numbers = []
    x = np.arange(-20, 161)
    figure_trajectories(a.data, res, out, numbers)
    figure_time_to_action(res, out, fleet_timelines(cache, x), x, numbers)
    figure_false_alarms(res, out, numbers)
    figure_cusum(a.data, res, out, numbers)
    pd.DataFrame(numbers, columns=["quantity", "value"]).to_csv(out / "paper_numbers.csv", index=False)
    for q, v in numbers:
        print(f"{q}: {v}")
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()