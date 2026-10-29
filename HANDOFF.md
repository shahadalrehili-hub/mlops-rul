# Handoff: from my part to the CI/CD pipeline

Project 7, MLOps Pipeline for Continuous Model Retraining. This file is for the person building the
CI/CD part (retraining, versioning, rollback, canary deployment, monitoring dashboard). It says what my
part delivers, how to call it, what it assumes, and what is not done yet.

**Split of work.** My part runs from the sensor messages to a decision. Yours runs from the decision to a
new model in service.

```
sensors -> JSON message -> preprocessing -> model v1 -> prediction           (mine)
                                     \-> monitor -> decision event           (mine)
decision event -> retrain -> evaluate/gate -> version -> canary -> promote/rollback   (yours)
```

---

## 0. Start here (15 minutes)

```bash
pip install -r requirements.txt
python run_all.py --data "PATH/TO/data/raw" --quick       # checks the setup (~3 min)
python examples/handoff_demo.py --data "PATH/TO/data/raw" --results results
```

`PATH/TO/data/raw` holds `train_FD00x.txt`, `test_FD00x.txt` and `RUL_FD00x.txt` for FD001–FD003
(NASA C-MAPSS). If you use the `results/` folder shipped with this package, the demo should print:

```
A. model v1, FD001 test RMSE 12.736   (reference 12.736)
C. conditions:   ... identical to saved results: True
C. sensor_drift: ... identical to saved results: True
```

If your `--quick` run wrote a new `results/`, its numbers differ slightly (1 seed). Point `--results` at
the shipped folder for the exact check.

`examples/handoff_demo.py` is the short version of this whole document in code. Read it next to this file.

---

## 1. What you receive

| File | What it is | Used for |
|---|---|---|
| `results/02_models/models/lightgbm_FD001_seed0.txt` | Model v1 (LightGBM booster) | Serving, baseline for the gate |
| `results/02_models/models/pipeline_FD001.joblib` | Model v1's fitted preprocessing (sensor list, scaling statistics, EMA α = 0.1) | **Always deployed together with the booster** |
| `results/02_models/model_card.json` | Training data, sensors, window, cap, α, scores over 3 seeds | Version metadata |
| `results/03_drift/drift_config.json` | Calibrated detector thresholds | Monitor configuration |
| `results/05_sensor_health/sensor_health.json` | CUSUM limit for sensor alarms (`limits.robust` = 51.53) | Monitor configuration |
| `results/03_drift/decision_rules.json` | K, H, R and the expected action per scenario | Decision rules |
| `results/03_drift/stream_messages_sample.jsonl` | 300 example input messages | Input schema |
| `results/03_drift/decisions_seed0.jsonl` | Example decision events, one stream per scenario | Output schema, test fixture |
| `results/SUMMARY.md` | All results | Reference numbers |
| `results/02_models/models/lstm_FD001_seed0.pt` | The rejected LSTM | Not needed for serving |
| `external/fela_pdm/` | Published FELA-PdM model (reference only) | Not deployed: its training code is not shipped, so it cannot be retrained |

Model v1 is the seed-0 LightGBM: trained on 80% of the FD001 training engines (the other 20% are the
validation engines). FD001 test RMSE 12.74 for this file; 12.97 ± 0.23 averaged over 3 seeds.

---

## 2. Input: one message per engine per flight

```json
{"time_step": 0, "engine_id": 1, "flight": 36,
 "settings": {"op1": -0.0001, "op2": 0.0002, "op3": 100.0},
 "sensors": {"s1_T2": 518.67, "s2_T24": 641.79, "...": "...", "s21_W32": 23.3602}}
```

- 3 settings and **all 21 sensors** in every message. Sensors are matched **by name**
  (`s4_T50` -> `s4`), never by position. `messages_to_frame()` in the demo does this.
- `flight` is the engine's own flight counter. `time_step` is fleet time (all engines in service send one
  message per step).
- The model needs the **last 30 flights of the same engine**. Your service must keep a per-engine history.
  An engine with fewer than 30 flights is padded with its first flight (that is how the model was trained).
- **True remaining life arrives late**: it is known only when the engine fails. These labels are the
  retraining data and the input of the "harm confirmed" signal.

In the simulation the 20-engine fleet is built from the NASA test files (`p7/stream.py`). The first
engines join part-way through their life; their earlier flights are kept as history (`step = -1`) and not
sent as messages.

---

## 3. Calling model v1

```python
model = ModelV1("results/02_models/models")     # class in examples/handoff_demo.py
df = messages_to_frame(lines)                    # columns unit, cycle, op1-3, s1-s21; sorted by unit, cycle
rul = model.predict_df(df)                       # one prediction per row, in flights
```

What happens inside (each step is in `p7/data.py`):

| Step | Setting | Fitted on |
|---|---|---|
| Keep 14 sensors (drop the 7 that do not vary) | std > 1e-3 and more than 2 values | FD001 train |
| Z-score per operating condition | mean and std per condition (1 condition in FD001) | FD001 train |
| EMA per engine | α = 0.1, pandas `ewm(adjust=True)` | none |
| 30-flight window -> 6 statistics per sensor | last, mean, std, min, max, slope -> 84 features | none |
| LightGBM | output clipped at 0; trained on target capped at 125 | FD001 train, 80% of engines |

Predictions above about 100 flights mean "healthy, far from failure". The model was never taught to tell
apart 130 and 200 flights left (cap 125).

---

## 4. Output: decision events (what your pipeline listens to)

```json
{"step": 247, "action": "RETRAIN", "reason": "3 engines with more than 3 sensors changed"}
{"step": 299, "action": "RECALIBRATE", "engine": 61, "joined": 241, "after": true, "fault": "sensor_drift", "sensors": ["s4 (T50)"]}
{"step": 274, "action": "INVESTIGATE", "reason": "fleet data changed (PSI on twin residuals)"}
{"step": 467, "action": "harm_confirmed", "reason": "DDM on engine errors (labels at failure)"}
```

The four lines come from different scenarios in `decisions_seed0.jsonl`. `joined`, `after` and `fault` exist only in the simulation (they are the ground truth used for scoring).
`scenario` is added in the saved file.

| Action | Means | Your pipeline should |
|---|---|---|
| `RETRAIN` | 3 engines (R) each have more than 3 sensors (K) disagreeing with the healthy model: the fleet's behaviour changed | Start retraining (section 6) |
| `RECALIBRATE` | One engine, 1–3 named sensors have disagreed for 20 flights (H): a sensor problem | **Do not retrain.** Send to maintenance, exclude that sensor's data from future training data (section 7) |
| `INVESTIGATE` | Fleet-level data shift (PSI on twin residuals), first alarm only | Early warning; show it on the dashboard; no automatic action |
| `harm_confirmed` | Model errors rose (DDM per failed engine); late, needs labels | Evidence for the gate; it is not itself a trigger |

### How well the decisions work (test seeds 0–4, rules chosen on seeds 10–12)

| Scenario | Expected | Correct | RETRAIN delay (steps) | Faulty engines recalibrated | Wrong RECALIBRATE per engine |
|---|---|---|---|---|---|
| none | nothing | 5/5 | – | – | 0% |
| conditions (FD002) | RETRAIN | 5/5 | 10 | – | 0% |
| fault_mode (FD003) | RETRAIN | 5/5 | 49 | – | **11.9%** |
| sensor_drift (T50) | RECALIBRATE | 5/5 | – | 89% | 0% |
| sensor_stuck (T50) | RECALIBRATE | 5/5 | – | 73% | 0% |
| sensor_spikes (T50) | RECALIBRATE | 5/5 | – | 70% | 0% |

Two things to design for:

1. **Under a new fault mode, some engines also get `RECALIBRATE`** (11.9% of engines). A new fault mode
   can look like a sensor fault on one engine. Suggested rule: after a `RETRAIN`, hold `RECALIBRATE`
   events from the same period for review instead of sending them to maintenance.
2. **`RETRAIN` means the data changed, not that the model got worse.** In the fault_mode stream the model's
   error barely moved (MAE 10.2 -> 10.8) and `harm_confirmed` never fired. Under new conditions it did
   (10.2 -> 45.6). Your gate (section 6) is what decides whether a retrained model is actually better.

---

## 5. The monitor: what it is made of, and what is not done yet

| Part | What it does | Fitted on | Threshold |
|---|---|---|---|
| Monitor preprocessing | Same as the model's, but EMA α = 0.3 (faults can be sudden) | FD001 train | – |
| Robust majority model + CUSUM | Per engine, per sensor: does this sensor disagree with the others? | FD001 train, 100 engines | 51.53 (`sensor_health.json`) |
| Twin + PSI on residuals | Fleet level: has the relation between sensors shifted? | Twin on 80% of train engines, reference = other 20% | 0.1667 (`psi_res`) |
| DDM per engine | Did errors rise, one value per failed engine? | Drift-free calibration streams | 3.0 sd, error threshold 12.92 (`ddm_eng`, `thr_eng`) |
| Decision rules | K = 3, H = 20, R = 3 | Development streams | `decision_rules.json` |

**Not done yet (my part, being finished):**

- The monitor runs over a **whole stream at once** (`Decider.events(stream, alarms)`), not one message at a
  time. For a live service it needs a step function: message in, event or nothing out.
- The monitor objects are **rebuilt from FD001 train at start-up** (a few seconds, deterministic). They are not
  saved as one file. The demo shows the rebuild and checks it gives identical decisions.
- **Re-fitting the monitor after a retrain is not implemented** (section 6, step 5).

Until then, the simulation (`drift.make_stream` + `decider.events`, as in the demo) is the way to produce
events for testing your pipeline. Every scenario × seed is reproducible.

---

## 6. Retraining: recipe, gate, and the step people forget

### 1. Data

Labels arrive only when engines fail, so the retraining set is: the old training data + the failed engines'
data. In the simulation, the "new data" for each scenario is the training file of that subset:

| Scenario | Add to FD001 train |
|---|---|
| conditions | `train_FD002.txt` |
| fault_mode | `train_FD003.txt` |
| sensor_* | nothing: these need recalibration, not retraining |

⚠️ **Engine IDs restart at 1 in every file.** Renumber before combining (for example FD002 units + 1000),
or two different engines are treated as one engine's history.

### 2. Train (tested; FD001 + FD002, seed 0)

```python
from p7 import config as C, data as D, models as M
t2 = t2.assign(unit=t2.unit + 1000)                         # renumber
new = pd.concat([t1, t2]).sort_values(["unit", "cycle"]).reset_index(drop=True)   # both from D.add_rul
pipe = D.Pipeline(new, alpha=C.MODEL_EMA_ALPHA)             # refit preprocessing on the new data
X, y, g = D.training_set(pipe, new)
m = M.train_one(M.LGBM, X, y, g, seed=0)                    # 80/20 split by engine, early stopping
m.save(Path("models/v2/lightgbm"))                          # writes lightgbm.txt
joblib.dump(pipe, "models/v2/pipeline.joblib")
```

The new preprocessing finds the 6 operating conditions with k-means and keeps **15 sensors, not 14**
(`s6` now varies). So the input of model v2 differs from v1. That is fine, because each model ships with its
own pipeline, but it breaks the monitor (step 5).

### 3. Evaluate (the gate)

```python
for fd, test in tests.items():                              # each test set from D.load + D.add_rul
    Xt, yt, _ = D.last_windows(pipe, test)
    print(fd, M.evaluate(m, Xt, yt)[0])                     # rmse, mae, nasa, rmse_uncapped
```

One run (seed 0): v2 scored FD001 RMSE 12.39 and FD002 RMSE 12.12. v1 scores 12.74 and 44.72.
Single seed; run 3 seeds before relying on it.

Suggested gate (your decision): promote only if (a) error on the new data is clearly lower than v1's, and
(b) error on FD001 test is not worse than v1's by more than the seed-to-seed spread (about 0.2–0.5 RMSE).
Never choose settings on the test sets; use validation (`m.val_rmse`) for any tuning.

### 4. Version

One version = **three things together**: booster, its preprocessing, and the monitor reference fitted on the
same data (step 5). Plus `model_card`-style metadata: training files, engine IDs, sensors, α, scores, seed.
Rolling back means rolling back all three.

### 5. Re-fit the monitor (not optional)

The monitor compares incoming data with what was normal in **the data it was fitted on** (FD001). After
retraining on new conditions, the new normal looks abnormal to the old monitor, and it will keep saying
`RETRAIN` forever. It also expects the 14 FD001 sensors, and v2 uses 15. After each promotion: refit the
monitor preprocessing, robust model, twin and reference on the new training data, and recalibrate the
thresholds. **This step is not coded yet (section 5).** Until it is, treat any event after a promotion as
unreliable.

### 6. Canary

The fleet has 20 engines, so a 10% canary is 2 engines, and labels arrive only at failure (often 100+
flights later). Error-based comparison of v1 vs v2 on a canary will take very long. Practical option:
**shadow mode**. v2 predicts next to v1 on all engines without being used; compare when enough engines
have failed. Meanwhile watch fast signals: prediction range, share of predictions near 0, crashes, latency.

---

## 7. Sensors on the pipeline: cases to handle

| Case | What happens now | What your pipeline should do |
|---|---|---|
| A sensor drifts, sticks or spikes | `RECALIBRATE` with engine and sensor name | No retrain. Exclude that engine-sensor's data after the alarm from future training data, or the model learns the fault as normal |
| Sensor repaired or replaced | Monitor state for that engine (EMA, CUSUM) still holds the fault | Reset that engine's monitor state. Not coded yet; ask me |
| A sensor is added, removed or renamed | Message schema changes; the fitted pipeline expects the 21 FD001 sensors by name | New version: retrain model + preprocessing **and** refit the monitor. Not just a retrain |
| A reading is missing | **Not handled**: C-MAPSS has no missing values, so the code never needed it | Decide a policy before going live: carry the last value forward (study guide 4.4) or drop the message. `messages_to_frame()` raises an error today |
| A sensor in different units | Wrong values reach the model silently | Convert at ingestion; validate ranges against training data |
| Two or three sensors fail at once | Tested up to 3 at once on one engine: detection 71–100% depending on fault type; names the faulty sensors exactly 49–97% of the time (`sensor_health_summary.csv`) | More than 3 flagged sensors on one engine is read as "behaviour changed", counting towards `RETRAIN` |

---

## 8. Limits you should know

- All faults are **simulated**: C-MAPSS has no recorded sensor faults. Fleet faults were injected in one
  sensor (T50).
- The development and test streams draw from the same 100 FD001 test engines (different orders and seeds).
- Only FD001 as the starting regime. FD004 not used.
- Monitor EMA α = 0.3 was not tuned.
- DDM/ADWIN on single flights still give false alarms; the decision layer does not use them, except
  DDM per engine for `harm_confirmed`.

---

## 9. Where things are in the code

| File | What |
|---|---|
| `p7/config.py` | Every setting, with its reason |
| `p7/data.py` | Loading, preprocessing, `Pipeline` |
| `p7/models.py` | LightGBM, LSTM, `train_one`, `evaluate`, metrics |
| `p7/modeling.py` | Trains both models, picks one, saves model v1 |
| `p7/ablation.py` | Experiment that chose EMA α = 0.1 |
| `p7/stream.py` | Simulated 20-engine fleet and scenarios |
| `p7/drift.py` | Detectors (DDM, ADWIN, PSI, PSI on residuals), calibration |
| `p7/attribution.py` | Twin (each sensor predicted from the other 13) |
| `p7/sensor_health.py` | Robust majority model, CUSUM, limit calibration |
| `p7/decision.py` | Decision rules and events |
| `p7/external.py` | FELA-PdM acceptance test |
| `run_all.py` | Runs everything, writes `results/` |
| `examples/handoff_demo.py` | The calls you need, with checks |

Questions for you, so I can finish the monitor in the form you need:

1. Which tools are you using (GitHub Actions, MLflow, Docker, other)?
2. How should events reach your pipeline: file, HTTP call, message queue, Python function call?
3. What gate do you want (section 6.3)?
4. Canary or shadow mode, and what size?
