import json
from datetime import date
import joblib
from . import drift as DR, decision as DE


def save(path, pipe, twin, res_ref, ref, p, thr, decider, trained_on):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(pipe=pipe, twin=twin, res_ref=res_ref, ref=ref, p=p, thr=thr, decider=decider),
                path.with_suffix(".joblib"))
    card = dict(trained_on=trained_on, saved=str(date.today()), sensors=list(pipe.sensors),
                conditions=1 if pipe.km is None else int(pipe.km[-1].n_clusters),
                directions=int(decider.rob.B.shape[1]), cusum_limit=round(float(decider.lim), 2),
                psi_limit=round(float(p["psi_res"]), 4), K=DE.K, H=DE.H, R=int(decider.R), share=decider.share,
                frozen_check=decider.check_frozen, ddm_error_threshold=round(float(thr), 2))
    path.with_suffix(".json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def load(path):
    return joblib.load(path.with_suffix(".joblib"))


def decide(mon, st):
    alarms = DR.detect(st, mon["thr"], mon["ref"], mon["p"], mon["twin"], mon["res_ref"])
    return mon["decider"].events(st, alarms)