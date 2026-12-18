"""Fleet monitor: a release's monitor (Abeer's twin + CUSUM + PSI + DDM) run on live fleet data.

Its inputs are what the Mac really receives:
  telemetry  one reading + prediction per engine per flight, forwarded by the edges
  labels     an engine's true end of life, known only once it has failed (maintenance record)
Every few seconds the monitor decides on the whole fleet history so far. Its rules are causal
(each decision only uses data up to its own time step), so every run repeats the earlier events
and may add new ones; only the new ones are reported.
"""
import time

import numpy as np
import pandas as pd

from p7 import config as C, decision as DE, drift as DR

REASONS = {
    "RECALIBRATE": f"1 to {DE.K} sensors of one engine off their expected values for {DE.H} flights",
    "INSPECT ENGINE": f"more than {DE.K} sensors of one engine changed, unlike the rest of the fleet",
}


def telemetry_row(t):
    """Telemetry message -> one row in Abeer's column names (unit, step, cycle, op1.., s1..)."""
    row = dict(unit=int(t["engine_id"]), step=int(t["time_step"]), cycle=int(t["flight"]),
               pred=float(t["predicted_rul"]), edge=t.get("edge"))
    row.update({k: float(v) for k, v in t["settings"].items()})
    row.update({k.split("_")[0]: float(v) for k, v in t["sensors"].items()})  # s4_T50 -> s4
    return row


class FleetHistory:
    """Everything the fleet has reported so far; shared by the active and the shadow monitor."""

    def __init__(self, max_rows=60000, keep_steps=600):
        self.rows, self.labels = [], {}
        self.max_rows, self.keep_steps = max_rows, keep_steps
        self.last_step, self.generation = -1, 0

    def add(self, telemetry):
        row = telemetry_row(telemetry)
        if 0 <= row["step"] < self.last_step - 100:  # time went back: the fleet simulation was restarted
            self.rows, self.labels, self.last_step = [], {}, -1
            self.generation += 1
        self.last_step = max(self.last_step, row["step"])
        self.rows.append(row)
        if len(self.rows) > self.max_rows:
            self.forget_old_engines()

    def add_label(self, engine_id, failed_after_flight, step):
        """True end of life of one engine, received at time step `step`."""
        self.labels[int(engine_id)] = (int(failed_after_flight), int(step))

    def forget_old_engines(self):
        """Bound memory: drop engines that stopped reporting long ago (their events are already out)."""
        last = {}
        for r in self.rows:
            last[r["unit"]] = max(last.get(r["unit"], -1), r["step"])
        now = max(last.values())
        gone = {u for u, s in last.items() if s < now - self.keep_steps}
        self.rows = [r for r in self.rows if r["unit"] not in gone]
        self.labels = {u: v for u, v in self.labels.items() if u not in gone}

    def frame(self):
        df = pd.DataFrame(self.rows).drop_duplicates(["unit", "step"], keep="last")  # MQTT may redeliver
        return df.sort_values(["step", "unit"]).reset_index(drop=True)


class FleetMonitor:
    def __init__(self, history, mon, version, semver, role="active"):
        self.history, self.mon, self.version, self.semver, self.role = history, mon, version, semver, role
        self.reported, self.decided_step = set(), -1
        self.generation = history.generation

    @property
    def labels(self):
        return self.history.labels

    def state(self):
        """The fleet history in the form Abeer's decider reads (as in p7.closed_loop.prepare)."""
        if not self.history.rows:
            return None
        df = self.history.frame()
        order = np.lexsort((df.step.to_numpy(), df.unit.to_numpy()))
        s = self.mon["pipe"].transform(df.iloc[order])[1]
        sm = np.empty_like(s)
        sm[order] = s
        live = (df.step >= 0).to_numpy()  # earlier flights only build each engine's history
        df, sm = df[live].reset_index(drop=True), sm[live]
        if df.empty:
            return None
        return dict(df=df.assign(after=False, fault=""), sm=sm, steps=df.step.to_numpy())

    def engine_errors(self, st):
        """Mean |prediction error| of each engine whose label has arrived, in order of arrival."""
        df = st["df"]
        known = df[df.unit.isin(self.labels)]
        if known.empty:
            return np.array([]), np.array([])
        end = known.unit.map(lambda u: self.labels[u][0])
        err = (known.pred - np.minimum(end - known.cycle, C.RUL_CAP)).abs()
        g = (pd.DataFrame(dict(unit=known.unit, e=err, arrive=known.unit.map(lambda u: self.labels[u][1])))
             .groupby("unit").agg(e=("e", "mean"), arrive=("arrive", "first")).reset_index())
        g = g[g.arrive <= st["steps"].max()].sort_values(["arrive", "unit"])
        return g.e.to_numpy(), g.arrive.to_numpy()

    def alarms(self, st):
        p, mon = self.mon["p"], self.mon
        psi = DR.psi_trace(mon["twin"].residuals(st["sm"]), st["steps"], mon["res_ref"])
        e, arrive = self.engine_errors(st)
        return {("PSI on residuals", "none needed"): [t for t, v in psi if v > p["psi_res"]],
                ("DDM", "delayed, per engine"): DR.ddm_alarms(e, arrive, p["thr_eng"], p["ddm_eng"]) if len(e) else []}

    def new_events(self, publish=True):
        """Decide on the history so far; return the events not reported before.
        publish=False marks them as reported without returning them (a monitor taking over mid-stream)."""
        if self.generation != self.history.generation:  # a new fleet history: start over
            self.reported, self.generation = set(), self.history.generation
        st = self.state()
        if st is None:
            return []
        self.decided_step = int(st["steps"].max())
        edges = st["df"].groupby("unit").edge.last()
        out = []
        for e in self.mon["decider"].events(st, self.alarms(st)):
            key = (e["action"], e.get("engine"), e["step"])
            if key in self.reported:
                continue
            self.reported.add(key)
            engine = e.get("engine")
            if not publish:
                continue
            out.append(dict(ts=round(time.time(), 3), action=e["action"], step=e["step"], engine=engine,
                            edge=edges.get(engine) if engine is not None else None,
                            sensors=e.get("sensors", []), reason=e.get("reason") or REASONS.get(e["action"], ""),
                            role=self.role, release_version=self.version, semver=self.semver))
        return out
