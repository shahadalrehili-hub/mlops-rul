# Project 7 (MSIOT105) — data, base model, data collection, drift detection

My part of "MLOps Pipeline for Continuous Model Retraining": everything from the raw NASA C-MAPSS files
to drift alerts that the CI/CD part (retraining, versioning, canary deployment) consumes.

## 1. Run it

```bash
pip install -r requirements.txt
python run_all.py --data "PATH/TO/data/raw"            # full run: 3 model seeds, 5 drift seeds
python run_all.py --data "PATH/TO/data/raw" --quick    # 1 seed each, to check the setup first
```

`PATH/TO/data/raw` is the folder that holds `train_FD001.txt … test_FD004.txt` and `RUL_FD001.txt …`
(in our project: `mlops-rul/data/raw`). FD001, FD002 and FD003 are required; FD004 is not used.

Time: about 5.5 min on 2 CPU cores (reference run). On a desktop CPU it is faster; the LSTM uses the GPU if
PyTorch finds CUDA. Tested with Python 3.13, numpy 2.5, pandas 3.0, scikit-learn 1.9, lightgbm 4.7, torch 2.14, river 0.26.

### Which model is monitored (deployed)

```bash
python run_all.py --data "PATH/TO/data/raw"                    # monitors our chosen model (LightGBM)
python run_all.py --data "PATH/TO/data/raw" --deployed fela    # monitors the pre-trained FELA-PdM
```

FELA-PdM (Lowdown Labs, Hugging Face `lowdown-labs/fela-pdm`, CC BY-NC 4.0 + Hippocratic 3.0, research
preview) is in `external/fela_pdm/`. Before it is used it must pass an acceptance test: the published FD001
result (RMSE 11.16, score 192) is reproduced from the shipped weights, otherwise the run stops. The test also
found a documentation defect: the output is RUL / 125, not cycles. Code: `p7/external.py`.

## 2. What it does (4 steps)

| Step | Code | Output folder |
|---|---|---|
| 1. Preprocessing, step by step, with numbers and a figure per step | `p7/story.py`, `p7/data.py` | `results/01_preprocessing` |
| 2. Base model: LightGBM vs LSTM, same inputs, same split, 3 seeds; pick by validation RMSE | `p7/models.py`, `p7/modeling.py` | `results/02_models` |
| 3. Simulated data collection (fleet stream) + drift detection (DDM, ADWIN, PSI) + alerts | `p7/stream.py`, `p7/drift.py` | `results/03_drift` |
| 4. Attribution pilot (preliminary): sensor fault vs normal wear | `p7/attribution.py` | `results/04_attribution` |
| 5. Sensor-health monitor: which sensor of which engine is faulty | `p7/sensor_health.py` | `results/05_sensor_health` |
| 6. Decisions: RETRAIN / RECALIBRATE / INVESTIGATE for the pipeline | `p7/decision.py` | `results/03_drift` |

**For the CI/CD part: read `HANDOFF.md` first.**

`results/SUMMARY.md` collects all numbers. All settings are in `p7/config.py`.

### Step 1 — preprocessing (FD001)
1. Name the 26 columns (unit, cycle, 3 settings, 21 sensors; names from Saxena et al. 2008, Table 2).
2. Target: RUL = last cycle − cycle, capped at 125 (Heimes 2008).
3. Drop sensors that do not change within an operating condition (7 in FD001 → 14 kept).
4. Z-score per operating condition (FD002 has 6 conditions, found with k-means).
5. Smooth each engine with an EMA: α = 0.1 for the base model (chosen on validation, `p7/ablation.py`), α = 0.3 for the monitors.
6. 30-flight windows → 6 statistics per sensor (last, mean, std, min, max, slope) → 84 features.
7. Split by engine (80/20), so no engine is in both train and validation.

### Step 2 — base model
- LightGBM on the 84 window features; LSTM (2×64) on the raw 30×14 windows.
- Both evaluated on the official test sets (truth capped at 125): RMSE, MAE, NASA score.
- FD002 and FD003 test sets are scored with the FD001 model to show how it breaks under change.
- Saved: `results/02_models/models/` (LightGBM `.txt`, LSTM `.pt`, fitted pipeline `.joblib`) and `model_card.json`.

### Step 3 — data collection and drift detection
- Fleet stream: the test engines are replayed as 20 engines in service at the same time; one message per
  engine per flight (`stream_messages_sample.jsonl` shows the JSON payload). Engines leave when their record
  ends and new ones join.
- True labels arrive late: an engine's true RUL is known only when it fails.
- Scenarios: none, conditions (FD002), fault_mode (FD003), sensor_drift, sensor_stuck, sensor_spikes (on T50, s4).
- Detectors: DDM and ADWIN on the model error (with immediate and with delayed labels), PSI on the sensor
  inputs (no labels needed).
- Two methods that target the cause of false alarms (normal wear):
  - **PSI on twin residuals**: a ridge "twin" predicts each sensor from the other 13 (fitted on 80% of the
    FD001 training engines, reference residuals from the other 20%). PSI watches the residuals, not the values.
  - **Per engine (delayed labels)**: DDM/ADWIN get one value per failed engine (its mean |error|) instead of
    hundreds of correlated flight errors.
- Calibration: every detector is tuned on separate drift-free streams (seeds 100–104) to the most sensitive
  setting with zero false alarms. Library defaults are also reported.
- Alerts for the CI/CD part: `alerts_seed0.jsonl`.

### Step 4 — attribution pilot
A ridge-regression "twin" predicts each sensor from the other 13. Wear moves sensors together (residual stays
flat); a faulty sensor breaks the relation (residual grows). AUC compares faulty vs clean engines.
One sensor, simulated faults, no tuning — a feasibility check for the research gap, not a result.

### Step 5 — sensor-health monitor
- Two models of "what each sensor should read", healthy FD001 training data only:
  leave-one-out twin (each sensor from the other 13) and a robust majority model (engine state estimated
  from all 14 sensors with a Tukey biweight fit that ignores sensors disagreeing with the majority).
- Per engine and per sensor, a two-sided CUSUM; the limit is set by 5-fold cross-fitting on the training
  engines (about 5% of healthy engines alarm over their whole life).
- Test: FD001 test engines with 1, 2 or 3 random sensors failing at once (drift 3 sd, drift 1 sd, stuck,
  spikes). Alerts name engine, sensor and flight, and recommend recalibration, not retraining.

## 3. Reading the drift results honestly
- With library defaults, all detectors alarm on the drift-free stream: normal engine wear looks like drift.
- PSI on twin residuals: no false alarms even at the library default threshold, and the fastest detection of
  all five changes in our runs. Limits: faults were injected in one sensor (T50) only, and it alarms on changes
  that do not hurt the model too.
- Per-engine aggregation removes the false alarms of DDM/ADWIN with delayed labels, but detection stays late:
  the bottleneck is the label delay itself.
- ADWIN on flight-level errors never reaches zero false alarms, even at δ = 1e-12, so its "detected" rate is not meaningful
  (it also "detects" the no-change scenario).
- Some changes PSI flags do not hurt the model (stuck sensor, fault mode); some do (conditions, sensor drift).
  Telling these apart is the research gap.

## 4. Data
NASA C-MAPSS (Saxena et al. 2008), NASA Prognostics Data Repository. Not included here.

CI: Jenkins runs the smoke test on every push to main.
