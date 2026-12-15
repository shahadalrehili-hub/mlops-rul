# Project 7 - results summary

Deployed model: **LightGBM**. Model seeds 3, stream seeds 5 on each half of the engines. Run time 16.9 min.

## 1. Models (FD001 test, mean of the model seeds)

| | LightGBM | XGBoost | LSTM |
|---|---|---|---|
| Validation RMSE | 11.49 | 11.54 | 13.55 |
| RMSE | 12.38 | 12.16 | 15.68 |
| MAE | 8.70 | 8.45 | 11.38 |
| R² | 0.904 | 0.908 | 0.846 |
| NASA score | 280 | 268 | 488 |

Deployed: 5-fold CV 11.31 ± 0.78, 312 trees, FD001 test RMSE 12.17, R² 0.908.

Cycle number as a feature (same model type, same seeds; the deployed model uses it):

| Features | Validation RMSE | Test RMSE | Test R² |
|---|---|---|---|
| sensors only | 12.13 ± 1.68 | 13.01 ± 0.39 | 0.895 |
| sensors + cycle (deployed) | 11.49 ± 1.23 | 12.38 ± 0.28 | 0.904 |

## 2. New data: before and after RETRAIN (test files)

| Test data | RMSE before | RMSE after | R² before | R² after |
|---|---|---|---|---|
| FD002 (new conditions) | 45.48 | 11.63 | -0.122 | 0.927 |
| FD003 (new fault mode) | 20.76 | 9.67 | 0.719 | 0.939 |
| FD004 (both) | 47.10 | 12.15 | -0.201 | 0.920 |

FD001 after RETRAIN: R² 0.907-0.914 (was 0.908).
Retraining uses the full training set of the new subset, i.e. engines that have already failed. In service these labels arrive only after RETRAIN is issued.

## 3. Decisions: fleet decision right in 79 of 80 runs

Calibrated on one half of the FD001 test engines and tested on the other half, then swapped. Sensor faults start at a random flight after a healthy period.

| Scenario | Right action | Fleet decision right | Speed | Faulty engines caught | Alerts that were right | Healthy engines alerted |
|---|---|---|---|---|---|---|
| No change | nothing | 100% | - | - | - | 0% |
| New conditions | RETRAIN | 100% | 32 steps | - | - | 1% |
| New fault mode | RETRAIN | 100% | 87 steps | - | - | 3% |
| Both | RETRAIN | 100% | 33 steps | - | - | 1% |
| Sensor drift | RECALIBRATE | 100% | 57 flights after onset | 54% | 100% | 0% |
| Sensor stuck | RECALIBRATE | 100% | 39 flights after onset | 86% | 100% | 0% |
| Sensor spikes | RECALIBRATE | 100% | 56 flights after onset | 33% | 100% | 0% |
| 4-5 sensors fail (5 engines) | INSPECT ENGINE | 90% | - | 24% | 22% | 0% |

4-5 sensors fail: only INSPECT ENGINE counts as right. 62% of the faulty engines got RECALIBRATE instead; 100% of those RECALIBRATE alerts named a sensor that had failed.

Healthy engines alerted: engines without an injected sensor fault that received RECALIBRATE or INSPECT ENGINE; in the RETRAIN scenarios only until RETRAIN, when the monitor is replaced. The CUSUM limit is set so that about 5% of healthy engines raise a flag over their life.

Faulty engines caught, by flights left between fault onset and the end of the engine's record:

| Fault | 0-60 flights | 61-100 flights | over 100 flights |
|---|---|---|---|
| Sensor drift | 8% (43 of 508) | 100% (317 of 317) | 100% (175 of 175) |
| Sensor stuck | 72% (368 of 508) | 100% (317 of 317) | 100% (175 of 175) |
| Sensor spikes | 11% (56 of 506) | 45% (143 of 317) | 75% (133 of 177) |
| 4-5 sensors fail (5 engines) | 4% (1 of 28) | 46% (5 of 11) | 55% (6 of 11) |

Standard PSI against PSI on twin residuals, both calibrated to zero alarms on change-free streams:

| Scenario | PSI: steps to alarm | PSI on residuals: steps to alarm |
|---|---|---|
| New conditions | 123 (100% of runs) | 32 (100% of runs) |
| New fault mode | 301 (100% of runs) | 60 (100% of runs) |
| Both | 126 (100% of runs) | 31 (100% of runs) |
| Sensor drift | never | 109 (100% of runs) |
| Sensor stuck | 578 (50% of runs) | 105 (100% of runs) |
| Sensor spikes | 121 (10% of runs) | 206 (100% of runs) |

Change-free streams, library default limit 0.25: standard PSI 184.6 false alarms per run, PSI on residuals 0.0.

## 4. Sensor faults on each of the 14 monitored sensors

| Fault | Fleet decision right | Faulty engines caught (mean) | Weakest sensor | Healthy engines alerted |
|---|---|---|---|---|
| Sensor drift | 100% | 54% | T30 (48%) | 0% |
| Sensor spikes | 100% | 36% | T30 (26%) | 0% |
| Sensor stuck | 100% | 90% | phi (90%) | 0% |

Per-sensor results: results/03_drift/sensor_sweep_summary.csv

## 5. After RETRAIN, mixed fleet: fleet decision right in 94 of 120 runs

| New data | No change | Sensor faults | Healthy engines alerted (no change) | Faulty engines caught | Stream RMSE before -> after |
|---|---|---|---|---|---|
| FD002 | 10 of 10 | 24 of 30 | 0% | 37% | 54.07 -> 12.72 |
| FD003 | 10 of 10 | 20 of 30 | 4% | 35% | 15.13 -> 9.45 |
| FD004 | 10 of 10 | 20 of 30 | 0% | 36% | 57.70 -> 13.49 |

Which part of the refit matters:

| Setup | Fleet decision right | Healthy engines alerted (no change) |
|---|---|---|
| monitor refitted | 94 of 120 | 1% |
| monitor not refitted | 0 of 120 | 6% |
| refitted, old CUSUM limit | 25 of 120 | 15% |
| refitted, old R and PSI limit | 94 of 120 | 1% |
