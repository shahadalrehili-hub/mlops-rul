import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from . import config as C, data as D, models as M, stream as S, drift as DR, decision as DE, sensor_health as SH
from . import monitor_store as MS
from .attribution import Twin

WORLDS = {"conditions": "FD002", "fault_mode": "FD003", "conditions_fault": "FD004"}
KINDS = ["none", "sensor_drift", "sensor_stuck", "sensor_spikes"]
SETUPS = ("monitor refitted", "monitor not refitted", "refitted, old CUSUM limit", "refitted, old R and PSI limit")


class Monitor:
    def __init__(self, train, sensors=None, k=2):
        self.pipe = D.Pipeline(train)
        if sensors is not None:
            self.pipe.sensors = [s for s in self.pipe.sensors if s in sensors]
            self.pipe.scaler = D.Scaler(train, D.conditions(train, self.pipe.km), self.pipe.sensors)
        sm = self.pipe.transform(train)[1]
        self.k = k
        units = train.unit.to_numpy()
        tr, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(sm, groups=units))
        self.twin = Twin(sm[tr])
        self.res_ref = self.twin.residuals(sm[ho])
        self.ref = sm
        held = SH.heldout_max(train, self.pipe.sensors, lambda z: SH.Robust(z, k=self.k))
        self.limit = float(np.quantile(held, SH.FA_TARGET))
        self.decider = DE.Decider(SH.Robust(sm, k=self.k), self.limit, self.pipe.sensors)
        self.conditions = 1 if self.pipe.km is None else int(self.pipe.km[-1].n_clusters)


def joined(a, b):
    return pd.concat([a, b.assign(unit=b.unit + 1000)]).sort_values(["unit", "cycle"]).reset_index(drop=True)


def mixed_fleet(fd, kind, pools, seed, sd):
    rng = np.random.default_rng(seed)
    pool = pools["FD001"] + pools[fd]
    first = S.draw(pool, C.N_BEFORE, rng)
    then = S.draw(pool, C.N_AFTER, rng)
    if kind != "none":
        then = [S.inject(e, kind, sd, rng) for e in then]
    return S._simulate([(e, False) for e in first] + [(e, True) for e in then], rng)


def prepare(df, t0, seed, model, pipe):
    df = df.rename(columns={"engine": "unit"})
    order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
    sm = pipe.transform(df.iloc[order])[1]
    p = model.predict_df(df.iloc[order])
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    p, sm = p[inv], sm[inv]
    live = (df.step >= 0).to_numpy()
    p, sm, df = p[live], sm[live], df[live].reset_index(drop=True)
    err = p - np.minimum(df.rul.to_numpy(), C.RUL_CAP)
    steps, arrive = df.step.to_numpy(), df.label_step.to_numpy()
    o = np.lexsort((np.random.default_rng(seed + 7).random(len(df)), arrive))
    o = o[arrive[o] <= steps.max()]
    s = pd.Series(np.abs(err)).groupby(steps).mean()
    return dict(df=df, t0=t0, err=err, sm=sm, steps=steps, step_mean=(s.to_numpy(), s.index.to_numpy()),
                delayed=(err[o], arrive[o]), engine=DR.per_engine(df, err, steps.max()),
                share_after=df.groupby("step").after.mean(), fault_sensor=C.FAULT_SENSOR)


def judge(kind, seed, st, mon, p, thr, decider=None):
    alarms = DR.detect(st, thr, mon.ref, p, mon.twin, mon.res_ref)
    ev = (decider or mon.decider).events(st, alarms)
    r = DE.score(kind, seed, st, ev)
    acts = [e["action"] for e in ev]
    r.update(psi_alarms=len(alarms[("PSI on residuals", "none needed")]), retrain_alerts=acts.count("RETRAIN"),
             recalibrate_alerts=acts.count("RECALIBRATE"), inspect_alerts=acts.count("INSPECT ENGINE"),
             investigate="INVESTIGATE" in acts)
    return r


def rmse_by_source(st):
    src = st["df"].source.to_numpy()
    return {fd: float(np.sqrt(np.mean(st["err"][src == fd] ** 2))) for fd in np.unique(src)}


def calibrated(mon, fd, pools, sd, model, thr):
    cal = [prepare(*mixed_fleet(fd, "none", pools, s, sd), s, model, mon.pipe) for s in DR.CAL_SEEDS]
    p = DR.calibrate(cal, thr, mon.ref, mon.twin, mon.res_ref)
    mon.decider.calibrate_R(cal)
    return p


def run(data_dir, out, old_model, old_abs_err, model_name, seeds=range(5)):
    out.mkdir(parents=True, exist_ok=True)
    cls = M.TREE_MODELS[model_name]
    trains = {fd: D.load(data_dir, fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
    trains = {fd: D.add_rul(tr, te, rul)[0] for fd, (tr, te, rul) in trains.items()}
    pools = {fd: S.engine_pool(data_dir, fd, fd) for fd in trains}
    halves = S.halves(pools)
    sd = float(pd.concat([e["rows"] for e in pools["FD001"]])[C.FAULT_SENSOR].std())
    old_thr = float(np.quantile(old_abs_err, 0.75))
    old_mon = Monitor(trains["FD001"])

    rows, errs, info = [], [], {}
    for sc, fd in WORLDS.items():
        new = joined(trains["FD001"], trains[fd])
        final, mpipe, cv, oof = M.deploy(cls, new, C.MODEL_EMA_ALPHA, seed=0)
        model = M.OnPipeline(final, mpipe, model_name)
        thr = float(np.quantile(oof, 0.75))
        mon = Monitor(new, old_mon.pipe.sensors, old_mon.k)
        p_full = calibrated(mon, fd, pools, sd, model, thr)
        MS.save(out / "monitors" / f"monitor_FD001+{fd}", mon.pipe, mon.twin, mon.res_ref, mon.ref, p_full, thr,
                mon.decider, f"FD001 + {fd} train")
        info[sc] = dict(added=fd, model_sensors=len(mpipe.sensors), monitor_sensors=len(mon.pipe.sensors),
                        conditions=mon.conditions, directions=mon.k, trees=cv["n_trees"],
                        cv_rmse=round(cv["cv_rmse_mean"], 2), psi_limit=round(p_full["psi_res"], 4),
                        cusum_limit=round(mon.limit, 2), R=mon.decider.R, old_cusum_limit=round(old_mon.limit, 2))
        print(f"  {fd}: retrained {model_name} ({cv['n_trees']} trees, CV {cv['cv_rmse_mean']:.2f}), monitor refitted: "
              f"{mon.conditions} conditions, {len(mon.pipe.sensors)} sensors, {mon.k} directions, "
              f"PSI limit {p_full['psi_res']:.4f}, CUSUM limit {mon.limit:.2f}, R {mon.decider.R}")
        for cal_h, eval_h in DR.FOLDS:
            fold = f"calibrate on {cal_h}, test on {eval_h}"
            cp, ep = halves[cal_h], halves[eval_h]
            old_cal = [DR.make_stream("none", s, DR.cal_pools(cp, pools), old_model, old_mon.pipe, sd) for s in DR.CAL_SEEDS]
            old_p = DR.calibrate(old_cal, old_thr, old_mon.ref, old_mon.twin, old_mon.res_ref)
            old_mon.decider.calibrate_R(old_cal)
            p = calibrated(mon, fd, cp, sd, model, thr)
            keep_lim = DE.Decider(mon.decider.rob, old_mon.limit, mon.pipe.sensors, R_engines=mon.decider.R)
            keep_r = DE.Decider(mon.decider.rob, mon.limit, mon.pipe.sensors, R_engines=old_mon.decider.R)
            p_old_psi = dict(p, psi_res=old_p["psi_res"])
            for kind in KINDS:
                for seed in seeds:
                    df, t0 = mixed_fleet(fd, kind, ep, seed, sd)
                    st = prepare(df, t0, seed, model, mon.pipe)
                    st_old = prepare(df, t0, seed, model, old_mon.pipe)
                    for x in (st, st_old):
                        x["fold"] = fold
                    for setup, m, x, pp, dec in ((SETUPS[0], mon, st, p, None), (SETUPS[1], old_mon, st_old, old_p, None),
                                                 (SETUPS[2], mon, st, p, keep_lim), (SETUPS[3], mon, st, p_old_psi, keep_r)):
                        rows.append(dict(world=sc, added=fd, setup=setup, **judge(kind, seed, x, m, pp, thr, dec)))
                    if kind == "none":
                        new_e = rmse_by_source(st)
                        old_e = rmse_by_source(prepare(df, t0, seed, old_model, old_mon.pipe))
                        for src in new_e:
                            errs.append(dict(world=sc, fold=fold, seed=seed, engines=src, before_retrain=old_e[src],
                                             after_retrain=new_e[src]))
            print(f"    {fold} done")

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "closed_loop_runs.csv", index=False)
    summ = (runs.groupby(["world", "setup", "scenario", "expected"], sort=False)
            .agg(correct=("correct", "mean"), retrain_issued=("retrain_issued", "mean"),
                 faulty_caught=("faulty_caught", "mean"), alert_precision=("alert_precision", "mean"),
                 healthy_alerted=("healthy_alerted", "mean"), recal_delay_flights=("recal_delay_flights", "mean"),
                 investigate=("investigate", "mean"), psi_alarms=("psi_alarms", "mean"),
                 runs=("seed", "size")).round(3).reset_index())
    summ.to_csv(out / "closed_loop_summary.csv", index=False)
    err = (pd.DataFrame(errs).groupby(["world", "engines"], sort=False)[["before_retrain", "after_retrain"]]
           .mean().round(2).reset_index())
    err.to_csv(out / "closed_loop_stream_error.csv", index=False)
    (out / "closed_loop.json").write_text(json.dumps(dict(
        worlds=info, seeds=list(seeds), calibration_seeds=list(DR.CAL_SEEDS),
        fleet="FD001 and new engines mixed; engines split in two halves, calibrate on one, test on the other, then swap",
        fault_sensor=f"{C.FAULT_SENSOR} ({C.SYM[C.FAULT_SENSOR]})", fault_sd=sd,
        refit=dict(model=f"{model_name}, same recipe as the first deployment, on FD001 + the new training engines",
                   monitor="pipeline, twin, robust model and CUSUM limit refitted on the same data, on the sensors "
                           "the monitor watched before; the robust model keeps the FD001 number of directions; "
                           "PSI limit and R recalibrated on mixed no-change streams (seeds 100-104)"),
        setups={SETUPS[1]: "model retrained, monitor and its limits kept from FD001",
                SETUPS[2]: "everything refitted except the CUSUM limit, kept from FD001",
                SETUPS[3]: "everything refitted except R and the residual PSI limit, kept from FD001"}),
        indent=2), encoding="utf-8")
    return summ, err, info