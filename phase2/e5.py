import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common import C, DE, OUT, config_hash, _js
from decide import Flex
from metrics import engine_level, prepare, cluster_ratio
from p7 import data as D, sensor_health as SH

SENSORS = ["NH", "NL", "WFE", "PS0", "P2", "P023", "P030", "P044", "P050", "P134", "T2", "T023", "T030", "T050"]
CONDS = ["XM", "ALT", "DTISA", "EPR"]
PCT = 95
D_OUT = OUT / "E5"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Adapter:
    def __init__(self, df):
        c = df[CONDS].to_numpy(float)
        self.cm, self.cs = c.mean(0), c.std(0)
        X = self._design(df)
        Y = df[[f"{s}_obs" for s in SENSORS]].to_numpy(float)
        self.coef = np.linalg.lstsq(X, Y, rcond=None)[0]
        self.sd = (Y - X @ self.coef).std(0)

    def _design(self, df):
        c = (df[CONDS].to_numpy(float) - self.cm) / self.cs
        return np.c_[np.ones(len(c)), c, c ** 2]

    def __call__(self, df):
        Y = df[[f"{s}_obs" for s in SENSORS]].to_numpy(float)
        return (Y - self._design(df) @ self.coef) / self.sd


def ordered(df):
    return df.sort_values(["engine_id", "flight_cycle"]).reset_index(drop=True)


def smooth(adapter, df):
    return D.ema_per_engine(adapter(df), df.engine_id.to_numpy(), C.EMA_ALPHA)


def per_engine_max(rob, sm, units):
    cs = SH.cusum_max(rob.residuals(sm), units)
    return pd.DataFrame(cs).groupby(units).max().max(axis=1)


def stream(df, sm, label):
    raw = df[[f"{s}_obs" for s in SENSORS]].to_numpy(float)
    st_df = pd.DataFrame(raw, columns=SENSORS)
    st_df["unit"] = df.engine_id.to_numpy()
    st_df["step"] = df.flight_cycle.to_numpy() - 1
    st_df["after"] = True
    st_df["fault"] = label
    return dict(df=st_df, sm=sm)


def fit(bench):
    C.SYM.update({s: s for s in SENSORS})
    tr = ordered(pd.read_parquet(bench / "DS02" / "parquet" / "train.parquet"))
    va = ordered(pd.read_parquet(bench / "DS02" / "parquet" / "val.parquet"))
    ad = Adapter(tr)
    sm_tr = smooth(ad, tr)
    rob = SH.Robust(sm_tr, k=2)
    sm_va = smooth(ad, va)
    vals = per_engine_max(rob, sm_va, va.engine_id.to_numpy())
    L = float(np.percentile(vals.to_numpy(), PCT, method="linear"))
    dec = DE.Decider(rob, L, SENSORS)
    st = stream(va, sm_va, "")
    F, res = dec.flags(st, with_residuals=True)
    c = cache(st, F, res, pd.DataFrame(dict(unit=va.engine_id.unique())), "none")
    flex = Flex(SENSORS)
    group = flex.similar_group(c)
    R = max(DE.R, group + 1)
    fitted = dict(adapter=ad, rob=rob, L=L, R=R)
    D_OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, D_OUT / "e5_fit.joblib")
    vals.rename("max_cusum").rename_axis("engine_id").reset_index().to_csv(D_OUT / "L_calibration_values.csv", index=False)
    info = dict(stage="fit", L=L, percentile=PCT, percentile_method="numpy linear interpolation (type 7)",
                calibration_engines=int(len(vals)), R=R, largest_group_on_DS02_val=int(group),
                adapter="per-sensor quadratic regression on standardised XM, ALT, DTISA, EPR; fitted and scaled on DS02 train only",
                train_engines=int(tr.engine_id.nunique()), val_engines=int(va.engine_id.nunique()),
                healthy_val_alerts=int(sum(e["action"] in ("RECALIBRATE", "INSPECT ENGINE") for e in Flex(SENSORS).events(c, 10 ** 9))),
                data_sha256={p: sha(bench / p) for p in ("DS02/parquet/train.parquet", "DS02/parquet/val.parquet")},
                script_sha256=sha(__file__), config_sha256=config_hash(),
                fit_sha256=sha(D_OUT / "e5_fit.joblib"))
    (D_OUT / "e5_fit.json").write_text(json.dumps(info, indent=2, default=_js), encoding="utf-8")
    print(json.dumps(info, indent=1, default=_js))


def cache(st, F, res, eng, scenario):
    df = st["df"]
    e = eng.copy()
    g = df.groupby("unit").step.agg(["min", "max", "size"])
    e["entry_step"] = e.unit.map(g["min"])
    e["exit_step"] = e.unit.map(g["max"])
    e["flights"] = e.unit.map(g["size"])
    for col, default in (("source", "DS"), ("after", True), ("fault", ""), ("faulty_sensors", ""), ("onset", -1)):
        if col not in e:
            e[col] = default
    e["onset_step"] = np.where(e.onset >= 0, e.entry_step + e.onset.clip(lower=0), -1)
    e["source_id"] = e.unit.astype(str)
    return dict(rows=df[["unit", "step"]], engines=e, F=F, res=res, alarms={}, t0=0, scenario=scenario)


def faults(bench, suite):
    m = pd.read_csv(bench / suite / "metadata" / "engine_manifest.csv", keep_default_na=False)
    m = m[m.split == "test"]
    rows = []
    for _, r in m.iterrows():
        if suite == "DS03":
            slots = [(r.fault_type, r.affected_sensor, int(r.fault_start_idx_zero_based))]
            group = f"single_{r.fault_type}"
        else:
            slots = [(r[f"fault_{k}_kind"], r[f"fault_{k}_measurement"], int(float(r[f"fault_{k}_start_idx_zero_based"])))
                     for k in "abc" if str(r[f"fault_{k}_on_available"]).strip() not in ("", "0", "0.0")]
            fam = pd.read_csv(bench / suite / "metadata" / "family_manifest.csv").set_index("family_id")
            group = fam.family_group[r.family_id]
        rows.append(dict(unit=int(r.engine_id), source=suite, family=r.family_id if suite == "DS04" else r.family_id,
                         group=group, n_faults=len(slots), kinds="+".join(sorted(k for k, _, _ in slots)),
                         faulty_sensors=",".join(sorted(s for _, s, _ in slots)),
                         onset=min(i for _, _, i in slots), fault="+".join(sorted(k for k, _, _ in slots)),
                         slot_starts=json.dumps({s: i for _, s, i in slots})))
    return pd.DataFrame(rows)


def alerts_table(ev, eng, label):
    e = eng.set_index("unit")
    out = []
    for a in ev:
        if a["action"] not in ("RECALIBRATE", "INSPECT ENGINE"):
            continue
        u = int(a["engine"])
        r = e.loc[u]
        named = {x.split(" ")[0] for x in a["sensors"]}
        bad = set(r.faulty_sensors.split(",")) if r.faulty_sensors else set()
        starts = json.loads(r.slot_starts) if "slot_starts" in e and isinstance(r.slot_starts, str) else {}
        active = {s for s, i in starts.items() if i + r.entry_step <= a["step"]}
        out.append(dict(split=label, unit=u, action=a["action"], step=a["step"], named=",".join(sorted(named)),
                        faulty=",".join(sorted(bad)), before_onset=bool(bad) and a["step"] < r.onset_step,
                        healthy_engine=not bad, named_true=len(named & bad), named_total=len(named),
                        active_at_alert=",".join(sorted(active)), exact_designed=named == bad,
                        exact_active=bool(active) and named == active))
    return out


def summarize(eng_rows, alerts):
    e = prepare(eng_rows.assign(eval_half="T", faulty=eng_rows.faulty.astype(bool)))
    al = pd.DataFrame(alerts)
    rows = []
    groups = [("all faulty", e.faulty)]
    groups += [(f"DS03 {k}", (e.source == "DS03") & (e.kinds == k)) for k in ("drift", "step")]
    groups += [(f"DS04 {g}", (e.source == "DS04") & (e.group == g)) for g in sorted(e[e.source == "DS04"].group.unique())]
    groups += [(f"{n} faulty sensors", e.faulty & (e.n_faults == n)) for n in (1, 2, 3)]
    groups += [("healthy DS02 test", e.source == "DS02")]
    for name, m in groups:
        g = e[m]
        row = dict(group=name, engines=len(g))
        if name.startswith("healthy"):
            r = cluster_ratio(g, "healthy_alerted", "is_healthy")
            row.update(healthy_alerted=r["value"], healthy_alerted_ci="not estimable" if r["collapsed"] else f"{r['lo']:.3f}-{r['hi']:.3f}")
        else:
            for lab, num, den in (("caught (RECALIBRATE after onset)", "caught", "is_faulty"),
                                  ("any alert after onset", "alerted", "is_faulty"),
                                  ("wrong action (INSPECT ENGINE)", "wrong_any", "is_faulty"),
                                  ("conditional sensor precision", "first_named_true", "first_named"),
                                  ("overall sensor precision", "named_true", "named_total"),
                                  ("conditional sensor recall", "faulty_named", "faulty_sensors_alerted"),
                                  ("overall sensor recall", "faulty_named", "n_faulty_sensors"),
                                  ("conditional exact match", "exact", "alerted"),
                                  ("overall exact match", "exact", "is_faulty")):
                if g[den].sum() == 0:
                    continue
                r = cluster_ratio(g, num, den)
                row[lab] = r["value"]
                row[lab + " CI"] = "not estimable" if r["collapsed"] else f"{r['lo']:.2f}-{r['hi']:.2f}"
            row["detection delay median"] = g[g.caught > 0].delay.median()
            units = set(g.unit)
            a = al[al.unit.isin(units)] if len(al) else al
            row["engines with an alert before onset"] = int(a[a.before_onset].unit.nunique()) if len(a) else 0
            ex = a[(~a.before_onset) & (~a.healthy_engine)].sort_values("step").groupby("unit").first() if len(a) else a
            row["first-alert exact match, active faults"] = float(ex.exact_active.mean()) if len(ex) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def test(bench):
    C.SYM.update({s: s for s in SENSORS})
    fitted = joblib.load(D_OUT / "e5_fit.joblib")
    info = json.loads((D_OUT / "e5_fit.json").read_text(encoding="utf-8"))
    if sha(D_OUT / "e5_fit.joblib") != info["fit_sha256"]:
        raise SystemExit("fit file changed since it was frozen")
    ad, rob, L, R = fitted["adapter"], fitted["rob"], fitted["L"], fitted["R"]
    dec = DE.Decider(rob, L, SENSORS)
    t_all = time.perf_counter()
    eng_rows, alerts, level_a, data = [], [], [], {}
    for suite in ("DS02", "DS03", "DS04"):
        df = ordered(pd.read_parquet(bench / suite / "parquet" / "test.parquet"))
        sm = smooth(ad, df)
        st = stream(df, sm, suite)
        F, res = dec.flags(st, with_residuals=True)
        if suite == "DS02":
            eng = pd.DataFrame(dict(unit=df.engine_id.unique(), source="DS02", group="healthy", n_faults=0, kinds="",
                                    family="", slot_starts="{}"))
        else:
            eng = faults(bench, suite)
        c = cache(st, F, res, eng, "sensor_" + suite if suite != "DS02" else "none")
        ev = Flex(SENSORS).events(c, 10 ** 9)
        e = engine_level(c, ev)
        e = e.merge(eng[["unit", "group", "n_faults", "kinds", "family"]], on="unit", how="left")
        eng_rows.append(e)
        alerts += alerts_table(ev, c["engines"], suite)
        data[suite] = (df, st, F, res, c)
        print(suite, "engines", df.engine_id.nunique(), "alerts", sum(a["action"] in ("RECALIBRATE", "INSPECT ENGINE") for a in ev),
              flush=True)
    E = pd.concat(eng_rows)
    s = summarize(E, alerts)
    flex = Flex(SENSORS)
    _, st2, F2, r2, c2 = data["DS02"]
    _, st4, F4, r4, c4 = data["DS04"]
    eng4 = c4["engines"]
    for fam, units in eng4.groupby("family").unit:
        keep4 = c4["rows"].unit.isin(set(units)).to_numpy()
        rows = pd.concat([c4["rows"][keep4], c2["rows"]]).reset_index(drop=True)
        cc = dict(rows=rows, engines=pd.concat([eng4[eng4.unit.isin(set(units))], c2["engines"]]),
                  F=np.vstack([F4[keep4], F2]), res=np.vstack([r4[keep4], r2]), alarms={}, t0=0, scenario="sensor_DS04")
        ch = flex.changed(cc)
        ev = flex.events(cc, R)
        level_a.append(dict(stream=f"family {fam}", faulty_engines=int(len(units)), changed_engines=len(ch),
                            changed_faulty=sum(u in set(units) for _, u, _ in ch),
                            largest_agreeing_group=flex.similar_group(cc, ch),
                            RETRAIN=any(x["action"] == "RETRAIN" for x in ev)))
    rows = pd.concat([c4["rows"], c2["rows"]]).reset_index(drop=True)
    cc = dict(rows=rows, engines=pd.concat([eng4, c2["engines"]]), F=np.vstack([F4, F2]), res=np.vstack([r4, r2]),
              alarms={}, t0=0, scenario="sensor_DS04")
    ch = flex.changed(cc)
    ev = flex.events(cc, R)
    level_a.append(dict(stream="all DS04 test engines", faulty_engines=int(eng4.unit.nunique()), changed_engines=len(ch),
                        changed_faulty=sum(u in set(eng4.unit) for _, u, _ in ch),
                        largest_agreeing_group=flex.similar_group(cc, ch),
                        RETRAIN=any(x["action"] == "RETRAIN" for x in ev),
                        RETRAIN_pattern=next((x["sensors"] for x in ev if x["action"] == "RETRAIN"), None)))
    E.to_csv(D_OUT / "engines.csv", index=False)
    pd.DataFrame(alerts).to_csv(D_OUT / "alerts.csv", index=False)
    s.to_csv(D_OUT / "summary_levels_B_C.csv", index=False)
    la = pd.DataFrame(level_a)
    la.to_csv(D_OUT / "level_A_streams.csv", index=False)
    (D_OUT / "e5_test.json").write_text(json.dumps(dict(
        stage="test", fit=info, test_data_sha256={f"{x}/parquet/test.parquet": sha(bench / x / "parquet" / "test.parquet")
                                                  for x in ("DS02", "DS03", "DS04")},
        script_sha256=sha(__file__), R=R, L=L, seconds=time.perf_counter() - t_all,
        family_streams_with_RETRAIN=int(la[la.stream.str.startswith("family")].RETRAIN.sum()),
        family_streams=int(la.stream.str.startswith("family").sum())), indent=2, default=_js), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(s.round(3).to_string(index=False))
    print(la.tail(1).to_string(index=False))
    print("family streams with RETRAIN:", int(la[la.stream.str.startswith("family")].RETRAIN.sum()), "of",
          int(la.stream.str.startswith("family").sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "test"], required=True)
    ap.add_argument("--bench", required=True)
    a, _ = ap.parse_known_args()
    bench = Path(a.bench)
    fit(bench) if a.stage == "fit" else test(bench)


if __name__ == "__main__":
    main()
