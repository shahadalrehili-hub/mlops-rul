"""Shared settings. Values follow the existing project code and the cited papers."""
SETTINGS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLS = ["unit", "cycle"] + SETTINGS + SENSORS
SYMBOLS = ["T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr", "Ps30", "phi",
           "NRf", "NRc", "BPR", "farB", "htBleed", "Nf_dmd", "PCNfR_dmd", "W31", "W32"]
SYM = dict(zip(SENSORS, SYMBOLS))

RUL_CAP = 125        # piecewise-linear target cap (Heimes 2008; Li, Ding & Sun 2018)
WINDOW = 30          # flights per input window (Li, Ding & Sun 2018)
EMA_ALPHA = 0.3        # smoothing for the MONITORS (faults can be sudden; less lag). Not tuned (stated limit)
MODEL_EMA_ALPHA = 0.1  # smoothing for the BASE MODEL, chosen on test-like validation (p7/ablation.py):
                       # wear is slow, so lag costs little and the noise reduction helps
VAL_FRACTION = 0.2   # validation engines, split by engine

# fleet stream
FLEET_SIZE = 20      # engines flying at the same time
N_BEFORE = 60        # engines that enter before the change
N_AFTER = 100        # engines that enter after the change
FAULT_SENSOR = "s4"  # T50, sensor used for injected sensor faults

# PSI
PSI_BINS = 10
PSI_WINDOW = 1000    # most recent rows compared with the reference
PSI_EVERY = 100      # rows between checks
PSI_THRESHOLD = 0.25 # "major shift" level commonly used for PSI

COLORS = {"navy": "#14213D", "orange": "#C8641E", "blue": "#2B5C8F", "grey": "#8A8F98",
          "red": "#B0322E", "green": "#2E7D4F", "purple": "#6B4FA0"}
