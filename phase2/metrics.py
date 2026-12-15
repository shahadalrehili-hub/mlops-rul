import numpy as np
import pandas as pd

from common import DE

PROCESS = ("conditions", "fault_mode", "conditions_fault")
ALERTS = ("RECALIBRATE", "INSPECT ENGINE")


def sensor_of(name):
    return name.split(" ")[0]


def faulty_set(s):
    return set(s.split(",")) if isinstance(s, str) and s else set()


def run_level(c, ev):
    t0 = c["t0"]
    rt = [e["step"] for e in ev if e["action"] == "RETRAIN"]
    after = [t for t in rt if t >= t0]
    return dict(retrain_issued=bool(rt), retrain_after_t0=bool(after), retrain_before_t0=any(t < t0 for t in rt),
                retrain_delay=(min(after) - t0) if after else np.nan, retrain_step=min(rt) if rt else np.nan,
                investigate_delay=next((e["step"] - t0 for e in ev if e["action"] == "INVESTIGATE" and e["step"] >= t0),
                                       np.nan),
                harm_confirmed=any(e["action"] == "harm_confirmed" for e in ev),
                n_recalibrate=sum(e["action"] == "RECALIBRATE" for e in ev),
                n_inspect=sum(e["action"] == "INSPECT ENGINE" for e in ev))


def engine_level(c, ev):
    sc = c["scenario"]
    eng = c["engines"].set_index("unit")
    rt = [e["step"] for e in ev if e["action"] == "RETRAIN"]
    until = min(rt) if sc in PROCESS and rt else np.inf
    by_unit = {}
    for e in ev:
        if e["action"] in ALERTS:
            by_unit.setdefault(int(e["engine"]), []).append(e)
    rows = []
    for u, r in eng.iterrows():
        bad = faulty_set(r.faulty_sensors) if sc.startswith("sensor") else set()
        faulty = len(bad) > 0
        onset = int(r.onset_step) if faulty else None
        alerts = sorted(by_unit.get(int(u), []), key=lambda e: e["step"])
        named_all = [(sensor_of(s), faulty and a["step"] >= onset and sensor_of(s) in bad)
                     for a in alerts if a["step"] < until for s in a["sensors"]]
        live = [a for a in alerts if a["step"] < until]
        row = dict(unit=int(u), source=r.source, source_id=r.source_id, after=bool(r.after), faulty=faulty,
                   n_faulty_sensors=len(bad), named_total=len(named_all), named_true=sum(ok for _, ok in named_all),
                   recal_any=any(a["action"] == "RECALIBRATE" for a in live),
                   inspect_any=any(a["action"] == "INSPECT ENGINE" for a in live),
                   first_alert_step=live[0]["step"] if live else np.nan,
                   onset_step=onset if faulty else np.nan, entry_step=int(r.entry_step), exit_step=int(r.exit_step))
        if faulty:
            expected = "RECALIBRATE" if len(bad) <= DE.K else "INSPECT ENGINE"
            post = [a for a in alerts if a["step"] >= onset]
            exp = [a for a in post if a["action"] == expected]
            oth = [a for a in post if a["action"] != expected]
            first = post[0] if post else None
            named = {sensor_of(s) for s in first["sensors"]} if first else set()
            left = int(r.flights - r.onset)
            row.update(expected=expected, caught=bool(exp), wrong_any=bool(oth), wrong_only=bool(oth) and not exp,
                       alerted=bool(post), caught_named=any(a["action"] == expected and
                                                            bool({sensor_of(s) for s in a["sensors"]} & bad) for a in exp),
                       delay=(exp[0]["step"] - onset) if exp else np.nan, flights_left=left,
                       left_bin="0-60" if left <= 60 else ("61-100" if left <= 100 else "over 100"),
                       first_named=len(named), first_named_true=len(named & bad), faulty_named=len(named & bad),
                       exact=bool(first) and named == bad, healthy_alerted=np.nan)
        else:
            row.update(expected="", caught=np.nan, wrong_any=np.nan, wrong_only=np.nan, alerted=np.nan,
                       caught_named=np.nan, delay=np.nan, flights_left=np.nan, left_bin="", first_named=np.nan,
                       first_named_true=np.nan, faulty_named=np.nan, exact=np.nan,
                       healthy_alerted=any(a["step"] < until for a in alerts))
        rows.append(row)
    return pd.DataFrame(rows)


def stratum(df):
    half = df["eval_half"].astype(str)
    return np.where(df.source == "FD001", "FD001-" + half, df.source)


def _counts(strata, clusters, B, rng):
    out = []
    for s in np.unique(strata):
        cl = np.unique(clusters[strata == s])
        w = rng.multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=B)
        out.append((cl, w))
    return out


def cluster_ratio(df, num, den, B=2000, seed=0, compare=None):
    d = df[df[den] > 0] if den else df
    if not len(d):
        return dict(value=np.nan, lo=np.nan, hi=np.nan, n=0, clusters=0, collapsed=True)
    strata = stratum(d)
    clusters = d.source_id.to_numpy()
    nums = d.groupby("source_id")[num].sum()
    dens = d.groupby("source_id")[den].sum() if den else d.groupby("source_id").size()
    rng = np.random.default_rng(seed)
    tn, td = np.zeros(B), np.zeros(B)
    for cl, w in _counts(strata, clusters, B, rng):
        tn += w @ nums.loc[cl].to_numpy(dtype=float)
        td += w @ dens.loc[cl].to_numpy(dtype=float)
    vals = tn / np.where(td > 0, td, np.nan)
    value = nums.sum() / dens.sum()
    collapsed = bool(np.nanmax(vals) - np.nanmin(vals) < 1e-12)
    lo, hi = (np.nan, np.nan) if collapsed else np.nanpercentile(vals, [2.5, 97.5])
    return dict(value=float(value), lo=float(lo), hi=float(hi), n=float(dens.sum()), clusters=int(len(nums)),
                collapsed=collapsed)


def paired_diff(a, b, num, den, keys, B=2000, seed=0):
    m = a.merge(b, on=keys, suffixes=("_a", "_b"))
    sel = (m[f"{den}_a"] > 0) | (m[f"{den}_b"] > 0) if den else np.ones(len(m), bool)
    m = m[sel]
    if not len(m):
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, collapsed=True, clusters=0)
    m = m.assign(source_id=m["source_id_a"], source=m["source_a"], eval_half=m["eval_half_a"])
    strata = stratum(m)
    g = m.groupby("source_id")
    na, nb = g[f"{num}_a"].sum(), g[f"{num}_b"].sum()
    da = g[f"{den}_a"].sum() if den else g.size()
    db = g[f"{den}_b"].sum() if den else g.size()
    rng = np.random.default_rng(seed)
    sa, sb, ta, tb = np.zeros(B), np.zeros(B), np.zeros(B), np.zeros(B)
    for cl, w in _counts(strata, m.source_id.to_numpy(), B, rng):
        sa += w @ na.loc[cl].to_numpy(dtype=float)
        sb += w @ nb.loc[cl].to_numpy(dtype=float)
        ta += w @ da.loc[cl].to_numpy(dtype=float)
        tb += w @ db.loc[cl].to_numpy(dtype=float)
    vals = sb / np.where(tb > 0, tb, np.nan) - sa / np.where(ta > 0, ta, np.nan)
    diff = nb.sum() / db.sum() - na.sum() / da.sum()
    collapsed = bool(np.nanmax(vals) - np.nanmin(vals) < 1e-12)
    lo, hi = (np.nan, np.nan) if collapsed else np.nanpercentile(vals, [2.5, 97.5])
    return dict(diff=float(diff), lo=float(lo), hi=float(hi), collapsed=collapsed, clusters=int(len(na)))


ENGINE_METRICS = [
    ("B faulty engines caught", "caught", "is_faulty"),
    ("B faulty engines caught, faulty sensor named (paper definition)", "caught_named", "is_faulty"),
    ("B wrong action (any)", "wrong_any", "is_faulty"),
    ("B wrong action only", "wrong_only", "is_faulty"),
    ("B healthy engines alerted", "healthy_alerted", "is_healthy"),
    ("C conditional sensor precision", "first_named_true", "first_named"),
    ("C overall sensor precision", "named_true", "named_total"),
    ("C conditional sensor recall", "faulty_named", "faulty_sensors_alerted"),
    ("C overall sensor recall", "faulty_named", "n_faulty_sensors"),
    ("C conditional exact match", "exact", "alerted"),
    ("C overall exact match", "exact", "is_faulty"),
]


def prepare(eng):
    e = eng.copy()
    e["is_faulty"] = e.faulty.astype(int)
    e["is_healthy"] = (~e.faulty).astype(int)
    for col in ("caught", "caught_named", "wrong_any", "wrong_only", "healthy_alerted", "exact", "alerted"):
        e[col] = e[col].fillna(False).astype(int)
    for col in ("first_named_true", "first_named", "faulty_named"):
        e[col] = e[col].fillna(0)
    e["faulty_sensors_alerted"] = np.where(e.alerted > 0, e.n_faulty_sensors, 0)
    return e
