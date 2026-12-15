import json

import pandas as pd

from common import CACHE, OUT, DR, MODELS, MS, load_stream, config_hash
from decide import Flex
from metrics import run_level, engine_level


def variants():
    v = [("REF", "reference", {}, "fixed")]
    v += [("E2", "H=0, R fixed", dict(H=0), "fixed"), ("E2", "H=0, R recalibrated", dict(H=0), "recalibrated")]
    v += [("E3", "theta=0, R fixed", dict(share=0.0), "fixed"),
          ("E3", "theta=0, R recalibrated", dict(share=0.0), "recalibrated")]
    for count in ("engine", "source"):
        for ev, W in (("historical", None), ("active", None), ("window", 199), ("window", 50), ("window", 100)):
            if count == "engine" and ev == "historical":
                continue
            name = f"count={count}, evidence={ev}" + (f", W={W}" if W else "")
            for rm in ("fixed", "recalibrated"):
                v.append(("E8", f"{name}, R {rm}", dict(count=count, evidence=ev, W=W), rm))
    return v


def main():
    sensors = MS.load(MODELS / "monitor_v1")["decider"].sensors
    cal = {h: [load_stream(CACHE / "cal" / h / f"seed{s}") for s in DR.CAL_SEEDS] for h in ("A", "B")}
    main_paths = sorted((CACHE / "main").glob("*/*.npz"))
    streams = [load_stream(p.with_suffix("")) for p in main_paths]
    runs, engines, rinfo = [], [], []
    for exp, name, kw, rmode in variants():
        flex = Flex(sensors, **kw)
        Rs = {h: (flex.calibrate_R(cal[h]) if rmode == "recalibrated" else 3) for h in ("A", "B")}
        rinfo.append(dict(experiment=exp, variant=name, R_cal_A=Rs["A"], R_cal_B=Rs["B"]))
        for c in streams:
            R = Rs[c["cal_half"]] if rmode == "recalibrated" else c["R"]
            ev = flex.events(c, R)
            key = dict(experiment=exp, variant=name, fold=c["fold"], cal_half=c["cal_half"], eval_half=c["eval_half"],
                       scenario=c["scenario"], seed=c["seed"], R=R)
            runs.append(dict(key, **run_level(c, ev), t0=c["t0"]))
            e = engine_level(c, ev)
            for k, val in key.items():
                e[k] = val
            engines.append(e)
        print(f"{exp:4s} {name:55s} R {Rs}", flush=True)
    d = OUT / "cache_experiments"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(runs).to_csv(d / "runs.csv", index=False)
    pd.concat(engines).to_csv(d / "engines.csv.gz", index=False)
    pd.DataFrame(rinfo).to_csv(d / "R_values.csv", index=False)
    (d / "provenance.json").write_text(json.dumps(dict(config_sha256=config_hash(), streams=len(streams),
                                                       variants=len(variants())), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
