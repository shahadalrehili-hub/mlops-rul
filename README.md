# Project 7 - MSIOT105 AI

RUL model for turbofan engines, a simulated fleet stream, and a monitor that decides between RETRAIN, RECALIBRATE and INSPECT ENGINE without waiting for labels.

## Run

```
pip install -r requirements.txt
python run_all.py --data "PATH/TO/CMAPSSData"
```

`--quick` runs one seed only, to check the setup. `--figures` only redraws the figures from an earlier run.

The data folder needs train, test and RUL files for FD001 to FD004 (NASA C-MAPSS, Turbofan Engine Degradation Simulation Data Set, from the NASA Prognostics Center of Excellence data repository).

The full run takes about 10 to 25 minutes depending on the machine. The deployed model is the one with the lowest mean validation RMSE over the training seeds. The decisions do not depend on the model.

## Code

- `p7/data.py` preprocessing
- `p7/story.py` preprocessing steps, one figure per step
- `p7/models.py`, `p7/modeling.py` LightGBM, XGBoost, LSTM and the deployed model
- `p7/ablation.py` smoothing and flight-number ablations
- `p7/retrain.py` retraining on FD001 + FD002/FD003/FD004
- `p7/stream.py` fleet simulation and scenarios
- `p7/drift.py` DDM, ADWIN, PSI, PSI on twin residuals
- `p7/attribution.py` sensor twin (ridge) pilot
- `p7/sensor_health.py` PCA with Tukey-weighted projection + CUSUM per engine
- `p7/decision.py` decision rules
- `p7/closed_loop.py` model and monitor refitted after RETRAIN
- `p7/monitor_store.py` save and load the monitor
- `p7/figures.py` figures for the paper
- `p7/external.py` acceptance test of a published pre-trained RUL model (FELA-PdM); not used by `run_all.py`
- `p7/config.py` settings
- `run_all.py` runs everything
- `watch.py` one fleet stream through the deployed model and monitor, prints the decisions
- `retrain_new.py` the RETRAIN job: model and monitor refitted on FD001 + new data

## Results

`results/SUMMARY.md` has the main numbers. The rest:

- `01_preprocessing` preprocessing steps
- `02_models` model comparison, retraining, saved model and monitor
- `03_drift` detectors and decisions
- `04_attribution` twin pilot
- `05_sensor_health` sensor fault tests
- `06_closed_loop` after RETRAIN
- `07_figures` figures for the paper
- `08_phase2` results of the paper experiments (E1–E8)

## Phase 2: paper experiments (E1–E8)

The `phase2` folder holds the stress tests reported in Sections 6 and 7 of the paper. Run them from this folder, in the order given in `phase2/RUN_ORDER.txt`. `phase2/protocol_rev10.txt` fixes the hypotheses, settings and metrics before the runs, and `phase2/reproduce.py` checks that the saved results are reproduced exactly.

`HANDOFF.md` is for the pipeline part.