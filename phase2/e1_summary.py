import pandas as pd

from common import OUT
from metrics import prepare, cluster_ratio

CELL = ["mode", "type", "m", "N"]


def main():
    d = OUT / "E1"
    runs = pd.read_csv(d / "variants_runs.csv")
    eng = pd.read_csv(d / "variants_engines.csv.gz", keep_default_na=False, na_values=[""])
    eng["faulty"] = eng.faulty.astype(str).eq("True")
    inj = pd.concat([pd.read_csv(p) for p in sorted(d.glob("injection_log_*.csv"))])
    infeasible = (inj[~inj.feasible.astype(str).eq("True")].groupby(["mode", "kind", "m", "N"]).size()
                  .rename("infeasible_runs").reset_index().rename(columns={"kind": "type"}))
    ref = runs[runs.variant == "reference"]
    e_ref = prepare(eng[eng.variant == "reference"])
    rows = []
    for key, g in ref.groupby(CELL, sort=True):
        e = e_ref[(e_ref[CELL] == pd.Series(key, index=CELL)).all(axis=1)]
        cov = cluster_ratio(e, "caught", "is_faulty")
        al = cluster_ratio(e, "alerted", "is_faulty")
        row = dict(zip(CELL, key), runs=len(g))
        for h in ("A", "B"):
            x = g[g.eval_half == h]
            row[f"false RETRAIN, test half {h}"] = f"{int(x.retrain_issued.sum())}/{len(x)}"
        row.update({
            "false RETRAIN total": int(g.retrain_issued.sum()),
            "steps from first onset to RETRAIN (median)": g.retrain_after_first_onset.median(),
            "faulty engines caught (expected action)": cov["value"],
            "caught 95% CI": "not estimable" if cov["collapsed"] else f"{cov['lo']:.2f}-{cov['hi']:.2f}",
            "faulty engines with any alert": al["value"],
            "faulty engines changed broadly (>K for 21 flights), mean per run": g.changed_faulty.mean(),
            "distinct sources among them, mean per run": g.changed_faulty_sources.mean(),
            "largest agreeing group, mean per run": g.largest_agreeing_group.mean(),
            "healthy engines alerted": e[~e.faulty].healthy_alerted.mean(),
            "overall sensor recall": e.faulty_named.sum() / max(e.n_faulty_sensors.sum(), 1),
            "overall sensor precision": e.named_true.sum() / max(e.named_total.sum(), 1),
        })
        rows.append(row)
    s = pd.DataFrame(rows).merge(infeasible, on=CELL, how="left").fillna({"infeasible_runs": 0})
    s.to_csv(d / "summary_reference_by_cell.csv", index=False)
    v = runs[runs.variant != "reference"]
    comp = (v.groupby(["experiment", "variant"] + CELL).retrain_issued.sum().rename("false_RETRAIN").reset_index()
            .merge(ref.groupby(CELL).retrain_issued.sum().rename("false_RETRAIN_reference").reset_index(), on=CELL))
    comp["difference"] = comp.false_RETRAIN - comp.false_RETRAIN_reference
    comp.to_csv(d / "summary_variants_false_retrain.csv", index=False)
    paired = v.merge(ref[["fold", "scenario", "seed", "retrain_issued", "retrain_step"]], on=["fold", "scenario", "seed"],
                     suffixes=("", "_ref"))
    paired["outcome_changed"] = paired.retrain_issued != paired.retrain_issued_ref
    (paired.groupby(["experiment", "variant"]).outcome_changed.sum().rename("runs_with_changed_RETRAIN_outcome")
     .reset_index().to_csv(d / "summary_variants_changed_runs.csv", index=False))
    print("written", d)


if __name__ == "__main__":
    main()
