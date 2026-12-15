import numpy as np
import pandas as pd

from common import CACHE, OUT, MODELS, MS, load_stream
from decide import Flex
from metrics import faulty_set


def main():
    sensors = MS.load(MODELS / "monitor_v1")["decider"].sensors
    flex = Flex(sensors)
    rows = []
    for p in sorted((CACHE / "E1").glob("*/*.npz")):
        c = load_stream(p.with_suffix(""))
        cell = c["cell"]
        changed = {u: sig for _, u, sig in flex.changed(c)}
        retrain = next((e for e in c["events"] if e["action"] == "RETRAIN"), None)
        in_pattern = set()
        if retrain is not None:
            pat = {s.split(" ")[0] for s in retrain["sensors"]}
            in_pattern = {u for u, sig in changed.items() if {sensors[j] for j, _ in sig} & pat}
        unit, step = c["rows"].unit.to_numpy(), c["rows"].step.to_numpy()
        for _, r in c["engines"].iterrows():
            bad = faulty_set(r.faulty_sensors)
            if not bad:
                continue
            idx = np.where(unit == r.unit)[0]
            idx = idx[np.argsort(step[idx])]
            post = idx[step[idx] >= r.onset_step]
            b = np.array([s in bad for s in sensors])
            F = c["F"][post] if len(post) else np.zeros((0, len(sensors)), bool)
            last = F[-1] if len(F) else np.zeros(len(sensors), bool)
            alerts = [e for e in c["events"] if e.get("engine") == r.unit and e["action"] in ("RECALIBRATE", "INSPECT ENGINE")
                      and e["step"] >= r.onset_step]
            rows.append(dict(fold=c["fold"], eval_half=c["eval_half"], seed=c["seed"], scenario=c["scenario"],
                             mode=cell["mode"], type=cell["type"], m=cell["m"], N=cell["N"], unit=int(r.unit),
                             source_id=r.source_id, flights_after_onset=int(len(post)),
                             monitor_any_flag=bool(F.any()), faulty_flagged=int(last[b].sum()),
                             healthy_flagged=int(last[~b].sum()), over_K=bool((last.sum()) > 3),
                             changed_broadly=r.unit in changed, part_of_retrain_pattern=r.unit in in_pattern,
                             engine_alert=bool(alerts),
                             retrain_issued=retrain is not None))
    d = pd.DataFrame(rows)
    out = OUT / "E1"
    d.to_csv(out / "detection_engines.csv.gz", index=False)
    s = (d.groupby(["mode", "type", "m", "N"])
         .agg(faulty_engines=("unit", "size"), monitor_any_flag=("monitor_any_flag", "mean"),
              faulty_sensors_flagged_mean=("faulty_flagged", "mean"), healthy_sensors_flagged_mean=("healthy_flagged", "mean"),
              over_K_flags=("over_K", "mean"), changed_broadly=("changed_broadly", "mean"),
              engine_alert=("engine_alert", "mean"), part_of_retrain_pattern=("part_of_retrain_pattern", "mean"),
              flights_after_onset_median=("flights_after_onset", "median"))
         .reset_index())
    s.to_csv(out / "detection_by_cell.csv", index=False)
    print("written", len(d), "faulty engines")


if __name__ == "__main__":
    main()
