# Handoff - pipeline part

This is what the pipeline needs from the model and monitor side, and what it has to do with each decision.

## 1. What you get after `run_all.py`

Folder `results/02_models/models/`:

| File | What it is |
|---|---|
| `deployed.json` | which model is deployed and its file names |
| `deployed_model.txt` (LightGBM) or `.json` (XGBoost) | the model, trained on all FD001 training engines |
| `pipeline_FD001.joblib` | preprocessing for the model (sensors, operating conditions, smoothing, cycle number) |
| `monitor_v1.joblib` | the monitor: its own preprocessing, twin, PCA model, CUSUM limit, PSI limit, R |
| `monitor_v1.json` | readable card of the monitor (limits, sensors, K, H, R) |

Version 1 = these files together. The model and the monitor are one unit: never replace one without the other.

Load them:

```python
from p7 import models as M, monitor_store as MS
model = M.load_deployed(folder)
mon = MS.load(folder / "monitor_v1")
```

## 2. Scripts

Both go in the project root next to `run_all.py`.

`watch.py` runs one fleet stream through the deployed model and monitor and prints every decision as one JSON line.

```
python watch.py --data PATH --models results/02_models/models --scenario conditions
python watch.py --data PATH --models v2 --monitor monitor_v2 --new FD002 --scenario sensor_stuck
```

Scenarios: none, conditions, fault_mode, conditions_fault, sensor_drift, sensor_stuck, sensor_spikes, sensor_multi. `--new` gives the mixed fleet after RETRAIN (FD001 + the new subset), with none or a sensor fault.

`retrain_new.py` is the RETRAIN job. It retrains the model and refits the monitor on FD001 + the new subset, saves version 2, and writes `retrain_report.json` with test RMSE before and after.

```
python retrain_new.py --data PATH --models results/02_models/models --new FD002 --out v2
```

Takes about 1 minute. The pipeline file in `v2` is still called `pipeline_FD001.joblib` (the name is fixed in the code), but it is fitted on FD001 + the new subset.

## 3. Input format

A sample stream is in `results/03_drift/stream_messages_sample.jsonl`. One message per engine per flight:

```json
{"time_step": 0, "engine_id": 1, "flight": 33, "settings": {"op1": -0.0, "op2": 0.0005, "op3": 100.0}, "sensors": {"s1_T2": 518.67, "s2_T24": 641.77, "...": 0}}
```

To feed the model, rows need the columns `unit, cycle, op1, op2, op3, s1 ... s21`, sorted by unit and cycle: `engine_id` -> unit, `flight` -> cycle, sensor keys without the symbol (`s2_T24` -> s2). The cycle number is a model feature, so it must be the real flight count of the engine.

## 4. What each decision means and what the pipeline does

Each decision is a JSON line, for example:

```json
{"step": 357, "action": "RETRAIN", "reason": "3 engines changed the same way (more than 3 sensors)", "sensors": ["s7 (P30)", "s8 (Nf)", "s12 (phi)", "s13 (NRf)", "s20 (W31)", "s21 (W32)"]}
{"step": 406, "action": "RECALIBRATE", "engine": 66, "joined": 305, "after": true, "fault": "sensor_drift", "sensors": ["s4 (T50)"]}
```

`after` and `fault` are the simulation's ground truth (which engines are new, which have an injected fault). A real stream would not have them; the pipeline must not use them.

| Action | Level | Meaning | Pipeline action |
|---|---|---|---|
| RETRAIN | fleet | at least R engines changed the same way on more than 3 sensors | run `retrain_new.py`, gate, deploy version 2 |
| INVESTIGATE | fleet | fleet data changed (PSI on twin residuals) | notify only, no model change |
| RECALIBRATE | engine | 1 to 3 sensors of one engine deviate for 21 flights | maintenance ticket for that engine and sensor, no model change |
| INSPECT ENGINE | engine | more than 3 sensors of one engine deviate, and the pattern is not shared by the fleet | maintenance ticket for the engine, no model change |
| harm_confirmed | fleet | DDM on engine errors after failure labels arrive | log only; it comes late |

## 5. Stages to build

1. **Train and register version 1.** Run `run_all.py` (or only the model part). Register the folder `results/02_models/models` as version 1 (model + monitor + both json cards).
2. **Serve and watch.** Stream messages, predict RUL, run the monitor, publish the decisions. `watch.py` shows the full path in one script.
3. **Act on decisions.** Use the table in section 4. Only RETRAIN changes the model.
4. **Retrain job.** Triggered by RETRAIN. Needs labelled run-to-failure engines of the new kind (here the FD00x training file). Run `retrain_new.py`.
5. **Gate.** Read `retrain_report.json`. Reference numbers from our run:

   | New data | New data test RMSE before -> after | FD001 test RMSE before -> after |
   |---|---|---|
   | FD002 | 45.48 -> 11.63 | 12.17 -> 11.94 |
   | FD003 | 20.76 -> 9.67 | 12.17 -> 11.75 |
   | FD004 | 47.10 -> 12.15 | 12.17 -> 12.22 |

   A rule of "FD001 must not get worse at all" fails FD004 (+0.05). Use a tolerance, and decide it with Abeer before writing it in the pipeline.
6. **Deploy version 2.** Replace model and monitor together. Keep version 1 for rollback.
7. **Watch version 2.** Same as stage 2 with `--monitor monitor_v2`.

## 6. Rules that must not change

- Model and monitor are deployed and rolled back together. With the model retrained and the old monitor kept, the right decision was taken in 0 of 120 runs.
- The refitted monitor keeps the same 14 sensors and 2 directions as version 1. `retrain_new.py` does this.
- The CUSUM limit, PSI limit and R are recalibrated after every retrain. Keeping the old CUSUM limit gave 25 of 120 right, against 94 of 120.
- Seeds are fixed. The same data, code and library versions give the same files (LSTM can differ between machines).

## 7. Known limits

- Retraining needs labelled run-to-failure engines of the new kind. In service these arrive only some time after RETRAIN.
- After RETRAIN the monitor catches about 36% of faulty engines; sensor spikes are not caught at all (the CUSUM limit is 257 to 298 instead of 52).
- With 4-5 failing sensors in one engine, 62% of those engines get RECALIBRATE instead of INSPECT ENGINE. The named sensor is a failed one, but the engine needs inspection.
- LSTM cannot be loaded as a deployed model. It was never selected.
