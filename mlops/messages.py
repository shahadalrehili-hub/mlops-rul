"""Sensor messages (JSON, one per engine per flight) -> the table the model pipeline expects.

Same conversion as messages_to_frame() in examples/handoff_demo.py (Abeer's handoff package).
Sensors are matched by NAME ('s4_T50' -> 's4'), never by position.
"""
import json

import pandas as pd

from p7 import config as C


def messages_to_frame(lines):
    rows = []
    for line in lines:
        m = json.loads(line) if isinstance(line, str) else line
        row = dict(unit=m["engine_id"], cycle=m["flight"], step=m["time_step"], **m["settings"])
        row.update({k.split("_")[0]: v for k, v in m["sensors"].items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    missing = [c for c in C.SETTINGS + C.SENSORS if c not in df]
    if missing:
        raise ValueError(f"messages lack {missing}: the pipeline was fitted on all of them")
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)
