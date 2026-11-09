# Project 7 - results summary

Seeds: models 3, drift 5. Run time 1.8 min.

**Deployed (monitored) model: LightGBM.**

## 1. Preprocessing (FD001)

- Raw: 20,631 rows x 26 columns = 536,406 numbers, 0 missing
- Target capped at 125: 8,031 rows (38.9%)
- Sensors: 21 -> 14 (dropped T2, P2, P15, epr, farB, Nf_dmd, PCNfR_dmd)
- EMA noise on engine 1 T50: 0.592 -> 0.136 (77% less) with alpha 0.3 (monitors); 0.048 (92% less) with alpha 0.1 (base model)
- Model input: LightGBM 17731 x 84 (windows x features); LSTM 17731 x 30 x 14 (windows x flights x sensors)

## 2. Base model (FD001 train, split by engine)

| Model | Val RMSE | FD001 test RMSE | FD001 MAE | NASA score | FD003 test RMSE | FD002 test RMSE | FD004 test RMSE | Train s |
|---|---|---|---|---|---|---|---|---|
| LSTM | 13.28 | 13.68 ± 0.64 | 10.03 | 345 | 45.90 | 51.73 | 52.76 | 4.2 |
| LightGBM | 12.13 | 13.01 ± 0.39 | 9.13 | 323 | 20.73 | 44.70 | 45.63 | 0.3 |

Chosen among our models: **LightGBM** (lowest mean test-like validation RMSE: validation engines cut at random flights and scored at the cut; test set not used to choose).

### Deployed model (the retraining recipe)

1. 5-fold cross-validation by engine (preprocessing fitted on the training folds only): held-out RMSE **11.96 ± 0.73** (per fold: 12.50, 11.34, 12.62, 11.03, 12.31). This is the number a deployment gate compares.
2. One LightGBM on **all 100 training engines** with 260 trees (mean of the folds' early-stopping points).

| Test set | RMSE | MAE | NASA score |
|---|---|---|---|
| FD001 | 13.06 | 9.17 | 322 |
| FD003 | 20.34 | 15.39 | 1169 |
| FD002 | 47.02 | 39.69 | 83847 |
| FD004 | 48.16 | 40.96 | 49820 |

| True remaining flights | Engines | RMSE | MAE | Bias |
|---|---|---|---|---|
| >125 | 11 | 11.72 | 8.59 | -8.56 |
| 76-125 | 46 | 16.45 | 12.63 | 5.12 |
| 31-75 | 18 | 12.20 | 8.95 | 4.83 |
| 0-30 | 25 | 4.03 | 3.23 | 1.65 |

### FD001 test error by phase of engine life (true remaining flights at the scored flight; mean over seeds)

Bias > 0: the model says more life is left than there is (late, the riskier side).

| Model | True remaining flights | Engines | RMSE | MAE | Bias |
|---|---|---|---|---|---|
| LightGBM | >125 | 11 | 10.79 | 8.48 | -8.43 |
| LightGBM | 76-125 | 46 | 16.69 | 12.70 | 5.42 |
| LightGBM | 31-75 | 18 | 11.51 | 8.71 | 5.13 |
| LightGBM | 0-30 | 25 | 4.05 | 3.17 | 1.67 |
| LSTM | >125 | 11 | 10.58 | 9.06 | -9.06 |
| LSTM | 76-125 | 46 | 17.07 | 13.33 | 2.35 |
| LSTM | 31-75 | 18 | 13.90 | 10.87 | 4.71 |
| LSTM | 0-30 | 25 | 4.64 | 3.79 | 1.71 |

### Smoothing factor for the base model (LightGBM; chosen on validation, test for information)

| alpha | Validation RMSE (test-like) | Validation, every flight | FD001 test RMSE |
|---|---|---|---|
| none (1.0) | 14.58 ± 1.84 | 13.44 | 12.39 ± 0.13 |
| 0.5 | 14.39 ± 1.32 | 13.21 | 12.36 ± 0.52 |
| 0.3 | 13.99 ± 1.71 | 12.69 | 12.39 ± 0.54 |
| 0.2 | 13.73 ± 1.69 | 12.51 | 13.21 ± 0.47 |
| 0.1 | 12.13 ± 1.68 | 11.45 | 13.01 ± 0.39 |

Best on validation: alpha = 0.1 (used for the base model: 0.1); monitors use alpha = 0.3.

## 3. Drift detection (calibrated on drift-free streams, seeds 100-104)

Calibrated settings: {"ddm_eng": 4.0, "ddm_eng_zero_alarms_reached": true, "adw_eng": 0.002, "adw_eng_zero_alarms_reached": true, "ddm_imm": 10.0, "ddm_imm_zero_alarms_reached": false, "ddm_del": 10.0, "ddm_del_zero_alarms_reached": false, "adw_imm": 1e-12, "adw_imm_zero_alarms_reached": false, "adw_del": 1e-12, "adw_del_zero_alarms_reached": false, "psi": 3.871978588231211, "thr_eng": 12.801691887888785, "psi_res": 0.16668758051581373}

| Scenario | Detector | Labels | Detected | Mean delay (steps) | Fleet changed at detection | Alarms before change | Model MAE before -> after |
|---|---|---|---|---|---|---|---|
| conditions | ADWIN | delayed | 100% | 93 | 0.62 | 2.40 | 10.0 -> 48.6 |
| conditions | ADWIN | delayed, per engine | 100% | 440 | 1.00 | 0.00 | 10.0 -> 48.6 |
| conditions | ADWIN | immediate | 100% | 54 | 0.48 | 0.40 | 10.0 -> 48.6 |
| conditions | DDM | delayed | 80% | 314 | 0.78 | 0.80 | 10.0 -> 48.6 |
| conditions | DDM | delayed, per engine | 100% | 337 | 1.00 | 0.00 | 10.0 -> 48.6 |
| conditions | DDM | immediate | 100% | 124 | 0.75 | 0.00 | 10.0 -> 48.6 |
| conditions | PSI | none needed | 100% | 132 | 0.87 | 0.00 | 10.0 -> 48.6 |
| conditions | PSI on residuals | none needed | 100% | 36 | 0.36 | 0.00 | 10.0 -> 48.6 |
| conditions_fault | ADWIN | delayed | 100% | 75 | 0.56 | 2.00 | 10.0 -> 52.0 |
| conditions_fault | ADWIN | delayed, per engine | 100% | 497 | 1.00 | 0.00 | 10.0 -> 52.0 |
| conditions_fault | ADWIN | immediate | 100% | 39 | 0.37 | 0.20 | 10.0 -> 52.0 |
| conditions_fault | DDM | delayed | 100% | 403 | 0.99 | 0.80 | 10.0 -> 52.0 |
| conditions_fault | DDM | delayed, per engine | 100% | 350 | 1.00 | 0.00 | 10.0 -> 52.0 |
| conditions_fault | DDM | immediate | 100% | 118 | 0.69 | 0.20 | 10.0 -> 52.0 |
| conditions_fault | PSI | none needed | 100% | 126 | 0.88 | 0.00 | 10.0 -> 52.0 |
| conditions_fault | PSI on residuals | none needed | 100% | 35 | 0.39 | 0.00 | 10.0 -> 52.0 |
| fault_mode | ADWIN | delayed | 100% | 39 | 0.31 | 2.60 | 10.1 -> 10.1 |
| fault_mode | ADWIN | delayed, per engine | 0% | n/a | n/a | 0.00 | 10.1 -> 10.1 |
| fault_mode | ADWIN | immediate | 100% | 314 | 0.97 | 0.20 | 10.1 -> 10.1 |
| fault_mode | DDM | delayed | 0% | n/a | n/a | 1.00 | 10.1 -> 10.1 |
| fault_mode | DDM | delayed, per engine | 0% | n/a | n/a | 0.00 | 10.1 -> 10.1 |
| fault_mode | DDM | immediate | 0% | n/a | n/a | 0.00 | 10.1 -> 10.1 |
| fault_mode | PSI | none needed | 100% | 324 | 1.00 | 0.00 | 10.1 -> 10.1 |
| fault_mode | PSI on residuals | none needed | 100% | 67 | 0.54 | 0.00 | 10.1 -> 10.1 |
| none | ADWIN | delayed | 100% | 39 | 0.31 | 2.60 | 10.1 -> 10.2 |
| none | ADWIN | delayed, per engine | 0% | n/a | n/a | 0.00 | 10.1 -> 10.2 |
| none | ADWIN | immediate | 100% | 378 | 0.88 | 0.20 | 10.1 -> 10.2 |
| none | DDM | delayed | 0% | n/a | n/a | 1.00 | 10.1 -> 10.2 |
| none | DDM | delayed, per engine | 0% | n/a | n/a | 0.00 | 10.1 -> 10.2 |
| none | DDM | immediate | 0% | n/a | n/a | 0.00 | 10.1 -> 10.2 |
| none | PSI | none needed | 0% | n/a | n/a | 0.00 | 10.1 -> 10.2 |
| none | PSI on residuals | none needed | 0% | n/a | n/a | 0.00 | 10.1 -> 10.2 |
| sensor_drift | ADWIN | delayed | 100% | 39 | 0.31 | 2.60 | 10.1 -> 16.2 |
| sensor_drift | ADWIN | delayed, per engine | 80% | 636 | 1.00 | 0.00 | 10.1 -> 16.2 |
| sensor_drift | ADWIN | immediate | 100% | 128 | 0.82 | 0.20 | 10.1 -> 16.2 |
| sensor_drift | DDM | delayed | 20% | 305 | 1.00 | 1.00 | 10.1 -> 16.2 |
| sensor_drift | DDM | delayed, per engine | 100% | 531 | 1.00 | 0.00 | 10.1 -> 16.2 |
| sensor_drift | DDM | immediate | 80% | 360 | 0.97 | 0.00 | 10.1 -> 16.2 |
| sensor_drift | PSI | none needed | 100% | 729 | 1.00 | 0.00 | 10.1 -> 16.2 |
| sensor_drift | PSI on residuals | none needed | 100% | 53 | 0.49 | 0.00 | 10.1 -> 16.2 |
| sensor_spikes | ADWIN | delayed | 100% | 42 | 0.38 | 2.20 | 10.1 -> 11.4 |
| sensor_spikes | ADWIN | delayed, per engine | 0% | n/a | n/a | 0.00 | 10.1 -> 11.4 |
| sensor_spikes | ADWIN | immediate | 100% | 465 | 0.96 | 0.40 | 10.1 -> 11.4 |
| sensor_spikes | DDM | delayed | 0% | n/a | n/a | 0.60 | 10.1 -> 11.4 |
| sensor_spikes | DDM | delayed, per engine | 0% | n/a | n/a | 0.00 | 10.1 -> 11.4 |
| sensor_spikes | DDM | immediate | 0% | n/a | n/a | 0.20 | 10.1 -> 11.4 |
| sensor_spikes | PSI | none needed | 0% | n/a | n/a | 0.00 | 10.1 -> 11.4 |
| sensor_spikes | PSI on residuals | none needed | 100% | 105 | 0.74 | 0.00 | 10.1 -> 11.4 |
| sensor_stuck | ADWIN | delayed | 100% | 39 | 0.31 | 2.60 | 10.1 -> 10.3 |
| sensor_stuck | ADWIN | delayed, per engine | 0% | n/a | n/a | 0.00 | 10.1 -> 10.3 |
| sensor_stuck | ADWIN | immediate | 100% | 391 | 0.88 | 0.20 | 10.1 -> 10.3 |
| sensor_stuck | DDM | delayed | 0% | n/a | n/a | 1.00 | 10.1 -> 10.3 |
| sensor_stuck | DDM | delayed, per engine | 0% | n/a | n/a | 0.00 | 10.1 -> 10.3 |
| sensor_stuck | DDM | immediate | 0% | n/a | n/a | 0.00 | 10.1 -> 10.3 |
| sensor_stuck | PSI | none needed | 100% | 242 | 1.00 | 0.00 | 10.1 -> 10.3 |
| sensor_stuck | PSI on residuals | none needed | 100% | 62 | 0.50 | 0.00 | 10.1 -> 10.3 |

### Reducing false alarms: methods compared (calibrated; detected rate / mean delay in steps)

| Method | Labels | False alarms, drift-free (default -> calibrated) | conditions | fault_mode | conditions_fault | sensor_drift | sensor_stuck | sensor_spikes |
|---|---|---|---|---|---|---|---|---|
| ADWIN | delayed | 54.6 -> 15.0 | 100% / 93 | 100% / 39 | 100% / 75 | 100% / 39 | 100% / 39 | 100% / 42 |
| ADWIN | delayed, per engine | 0.0 -> 0.0 | 100% / 440 | 0% / n/a | 100% / 497 | 80% / 636 | 0% / n/a | 0% / n/a |
| ADWIN | immediate | 12.2 -> 2.0 | 100% / 54 | 100% / 314 | 100% / 39 | 100% / 128 | 100% / 391 | 100% / 465 |
| DDM | delayed | 20.2 -> 1.0 | 80% / 314 | 0% / n/a | 100% / 403 | 20% / 305 | 0% / n/a | 0% / n/a |
| DDM | delayed, per engine | 0.0 -> 0.0 | 100% / 337 | 0% / n/a | 100% / 350 | 100% / 531 | 0% / n/a | 0% / n/a |
| DDM | immediate | 4.0 -> 0.0 | 100% / 124 | 0% / n/a | 100% / 118 | 80% / 360 | 0% / n/a | 0% / n/a |
| PSI | none needed | 184.6 -> 0.0 | 100% / 132 | 100% / 324 | 100% / 126 | 100% / 729 | 100% / 242 | 0% / n/a |
| PSI on residuals | none needed | 0.0 -> 0.0 | 100% / 36 | 100% / 67 | 100% / 35 | 100% / 53 | 100% / 62 | 100% / 105 |

Drift-free scenario, alarms per stream (all false):

- calibrated: ADWIN (delayed) 15.00
- calibrated: ADWIN (delayed, per engine) 0.00
- calibrated: ADWIN (immediate) 2.00
- calibrated: DDM (delayed) 1.00
- calibrated: DDM (delayed, per engine) 0.00
- calibrated: DDM (immediate) 0.00
- calibrated: PSI (none needed) 0.00
- calibrated: PSI on residuals (none needed) 0.00
- library default: ADWIN (delayed) 54.60
- library default: ADWIN (delayed, per engine) 0.00
- library default: ADWIN (immediate) 12.20
- library default: DDM (delayed) 20.20
- library default: DDM (delayed, per engine) 0.00
- library default: DDM (immediate) 4.00
- library default: PSI (none needed) 184.60
- library default: PSI on residuals (none needed) 0.00

## 4. Attribution pilot (preliminary)

```
{
  "wear": {
    "engines": 20,
    "sensor_value_change_sd": 2.07,
    "residual_first30": 0.775,
    "residual_last30": 0.775,
    "median_residual_first30": 0.874,
    "median_residual_last30": 0.782
  },
  "faults": {
    "drift 1 sd": {
      "auc_sensor_residual": 0.997,
      "auc_raw_value": 0.783
    },
    "drift 2 sd": {
      "auc_sensor_residual": 1.0,
      "auc_raw_value": 0.911
    },
    "drift 3 sd": {
      "auc_sensor_residual": 1.0,
      "auc_raw_value": 0.952
    },
    "stuck": {
      "auc_sensor_residual": 0.89,
      "auc_raw_value": 0.221
    },
    "spikes": {
      "auc_sensor_residual": 0.922,
      "auc_raw_value": 0.652
    }
  },
  "fault_mode_FD003": {
    "auc_median_residual": 0.76,
    "auc_max_residual": 0.709
  },
  "note": "AUC 0.5 = cannot tell apart, 1.0 = perfect. Preliminary: one sensor (T50), simulated faults, no tuning."
}
```

## 5. Sensor-health monitor (which sensor, which engine)

CUSUM limits: {"loo": 48.9, "robust": 51.5}; false-alarm rate on clean test engines: {"loo": 0.023, "robust": 0.023} (86 engines); 258 trials per cell.

| Method | Fault | Faulty sensors | Engines detected | Median delay (flights) | All faulty sensors flagged | Precision of flagged | Faulty sensors named exactly (top-m) |
|---|---|---|---|---|---|---|---|
| loo | drift_1sd | 1 | 66% | 54 | 64% | 0.84 | 88% |
| loo | drift_1sd | 2 | 78% | 47 | 57% | 0.78 | 61% |
| loo | drift_1sd | 3 | 83% | 43 | 50% | 0.76 | 44% |
| loo | drift_3sd | 1 | 100% | 31 | 100% | 0.68 | 100% |
| loo | drift_3sd | 2 | 100% | 28 | 98% | 0.67 | 72% |
| loo | drift_3sd | 3 | 100% | 25 | 96% | 0.66 | 56% |
| loo | spikes | 1 | 70% | 34 | 69% | 0.88 | 84% |
| loo | spikes | 2 | 89% | 22 | 53% | 0.85 | 54% |
| loo | spikes | 3 | 93% | 22 | 36% | 0.87 | 37% |
| loo | stuck | 1 | 68% | 32 | 68% | 0.81 | 84% |
| loo | stuck | 2 | 87% | 24 | 50% | 0.79 | 52% |
| loo | stuck | 3 | 94% | 22 | 35% | 0.77 | 26% |
| robust | drift_1sd | 1 | 60% | 56 | 60% | 0.95 | 90% |
| robust | drift_1sd | 2 | 71% | 51 | 54% | 0.93 | 81% |
| robust | drift_1sd | 3 | 74% | 49 | 48% | 0.93 | 71% |
| robust | drift_3sd | 1 | 100% | 31 | 100% | 0.97 | 100% |
| robust | drift_3sd | 2 | 100% | 29 | 98% | 0.94 | 97% |
| robust | drift_3sd | 3 | 100% | 28 | 96% | 0.94 | 94% |
| robust | spikes | 1 | 69% | 34 | 67% | 0.96 | 86% |
| robust | spikes | 2 | 90% | 24 | 55% | 0.98 | 81% |
| robust | spikes | 3 | 93% | 22 | 38% | 0.98 | 69% |
| robust | stuck | 1 | 63% | 34 | 62% | 0.97 | 83% |
| robust | stuck | 2 | 82% | 25 | 45% | 0.98 | 62% |
| robust | stuck | 3 | 92% | 23 | 32% | 0.97 | 49% |

## 6. Decisions: what the monitor tells the pipeline to do (test seeds 0-4; rules set on seeds 10-12)

Rules: K=3 (1..K flagged sensors = sensor problem), H=20 flights hold, R=3 engines changed -> RETRAIN.

| Scenario | Expected | Correct decision | RETRAIN issued | RETRAIN delay (steps) | Faulty engines recalibrated (T50 named) | Recalibrate delay (flights) | Wrong RECALIBRATE per engine | INVESTIGATE delay | Harm confirmed (DDM) |
|---|---|---|---|---|---|---|---|---|---|
| none | nothing | 100% | 0% | n/a | n/a | n/a | 0.0% | n/a | 0% |
| conditions | RETRAIN | 100% | 100% | 10 | n/a | n/a | 0.0% | 36 | 100% |
| fault_mode | RETRAIN | 100% | 100% | 49 | n/a | n/a | 11.9% | 67 | 0% |
| conditions_fault | RETRAIN | 100% | 100% | 12 | n/a | n/a | 0.0% | 35 | 100% |
| sensor_drift | RECALIBRATE | 100% | 0% | n/a | 89% | 56 | 0.0% | 53 | 100% |
| sensor_stuck | RECALIBRATE | 100% | 0% | n/a | 73% | 49 | 0.0% | 62 | 0% |
| sensor_spikes | RECALIBRATE | 100% | 0% | n/a | 70% | 66 | 0.0% | 105 | 0% |