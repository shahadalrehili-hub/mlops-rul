import json

import numpy as np
import pandas as pd

from common import CACHE, OUT, DR, MODELS, MS, load_stream, config_hash, _js
from decide import Flex
from metrics import run_level, engine_level

E3_CELLS = dict(mode="staggered", m=(4, 6), N=(3, 5, 10))


def variants():
    v = [("REF", "reference", {}), ("E3", "theta=0", dict(share=0.0))]
    for count in ("engine", "source"):
        for ev, W in (("historical", None), ("active", None), ("window", 199), ("window", 50), ("window", 100)):
            if count == "engine" and ev == "historical":
                continue
            v.append(("E8", f"count={count}, evidence={ev}" + (f", W={W}" if W else ""), dict(count=count, evidence=ev, W=W)))
    return v


def in_e3(cell):
    return cell["mode"] == E3_CELLS["mode"] and cell["m"] in E3_CELLS["m"] and cell["N"] in E3_CELLS["N"]


def main():
    sensors = MS.load(MODELS / "monitor_v1")["decider"].sensors
    cal = {h: [load_stream(CACHE / "cal" / h / f"seed{s}") for s in DR.CAL_SEEDS] for h in ("A", "B")}
    paths = sorted((CACHE / "E1").glob("*/*.npz"))
    flexes = []
    for exp, name, kw in variants():
        f = Flex(sensors, **kw)
        Rs = {h: f.calibrate_R(cal[h]) for h in ("A", "B")}
        flexes.append((exp, name, f, Rs))
    runs, engines, check = [], [], dict(streams=0, reference_identical=0)
    for p in paths:
        c = load_stream(p.with_suffix(""))
        cell = c["cell"]
        src = c["engines"].set_index("unit").source_id
        bad_units = c["engines"][c["engines"].faulty_sensors != ""].unit
        for exp, name, f, Rs in flexes:
            if exp == "E3" and not in_e3(cell):
                continue
            for rmode in ("fixed", "recalibrated"):
                R = c["R"] if rmode == "fixed" else Rs[c["cal_half"]]
                if exp == "REF" and rmode == "recalibrated":
                    continue
                if rmode == "recalibrated" and R == c["R"]:
                    continue
                ev = f.events(c, R)
                if exp == "REF":
                    check["streams"] += 1
                    same = [json.dumps(x, sort_keys=True, default=_js) for x in ev] == \
                           [json.dumps(x, sort_keys=True, default=_js) for x in c["events"]]
                    check["reference_identical"] += int(same)
                key = dict(experiment=exp, variant=f"{name}, R {rmode}" if exp != "REF" else name, fold=c["fold"],
                           cal_half=c["cal_half"], eval_half=c["eval_half"], scenario=c["scenario"], seed=c["seed"], R=R,
                           mode=cell["mode"], m=cell["m"], N=cell["N"], type=cell["type"])
                first_onset = int(c["engines"].loc[c["engines"].faulty_sensors != "", "onset_step"].min())
                changed = f.changed(c)
                rl = run_level(c, ev)
                rl.update(first_onset=first_onset,
                          retrain_after_first_onset=(rl["retrain_step"] - first_onset) if rl["retrain_issued"] else np.nan,
                          changed_engines=len(changed),
                          changed_faulty=sum(u in set(bad_units) for _, u, _ in changed),
                          changed_faulty_sources=len({src[u] for _, u, _ in changed if u in set(bad_units)}),
                          faulty_sources=int(src[bad_units].nunique()), largest_agreeing_group=f.similar_group(c, changed))
                runs.append(dict(key, **rl, t0=c["t0"]))
                e = engine_level(c, ev)
                for k, v in key.items():
                    e[k] = v
                engines.append(e)
    d = OUT / "E1"
    pd.DataFrame(runs).to_csv(d / "variants_runs.csv", index=False)
    pd.concat(engines).to_csv(d / "variants_engines.csv.gz", index=False)
    (d / "variants_provenance.json").write_text(json.dumps(dict(
        config_sha256=config_hash(), check=check,
        R={name: Rs for _, name, _, Rs in flexes}), indent=2, default=_js), encoding="utf-8")
    print(json.dumps(check), flush=True)


if __name__ == "__main__":
    main()
