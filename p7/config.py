SETTINGS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLS = ["unit", "cycle"] + SETTINGS + SENSORS
SYMBOLS = ["T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr", "Ps30", "phi",
           "NRf", "NRc", "BPR", "farB", "htBleed", "Nf_dmd", "PCNfR_dmd", "W31", "W32"]
SYM = dict(zip(SENSORS, SYMBOLS))

RUL_CAP = 125
WINDOW = 30
EMA_ALPHA = 0.3
MODEL_EMA_ALPHA = 0.1
USE_CYCLE = True
VAL_FRACTION = 0.2

FLEET_SIZE = 20
N_BEFORE = 60
N_AFTER = 100
FAULT_SENSOR = "s4"

PSI_BINS = 10
PSI_WINDOW = 1000
PSI_EVERY = 100
PSI_THRESHOLD = 0.25

COLORS = {"navy": "#14213D", "orange": "#1E7151", "blue": "#8E6BB0", "grey": "#8A8F98",
          "red": "#7A1F3D", "green": "#2E7D4F", "purple": "#6B4FA0"}