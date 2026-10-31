"""Loading and preprocessing of NASA C-MAPSS.

Steps (each one is a slide in the deck):
  1. name and order the columns         readme.txt + Saxena et al. (2008), Table 2
  2. derive the target (RUL, capped)    Heimes (2008); Li, Ding & Sun (2018)
  3. drop sensors that never change     Topic 3, feature selection (variance threshold)
  4. z-score per operating condition    Topic 3, normalization; Pasa et al. (2019)
  5. smooth with an EMA, per engine     Topic 3, cleaning
  6. 30-flight windows + 6 statistics   Topic 3, windowing and statistical features
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from numpy.lib.stride_tricks import sliding_window_view
from . import config as C


def load(data_dir, fd):
    d = Path(data_dir)
    rd = lambda n: pd.read_csv(d / f"{n}_{fd}.txt", sep=r"\s+", header=None, names=C.COLS)
    train, test = rd("train"), rd("test")
    rul = pd.read_csv(d / f"RUL_{fd}.txt", header=None)[0].to_numpy()
    for df in (train, test):
        df.sort_values(["unit", "cycle"], inplace=True)
        df.reset_index(drop=True, inplace=True)
    return train, test, rul


def add_rul(train, test, rul_last, cap=C.RUL_CAP):
    """Train: last cycle minus cycle. Test: answers-file value at the last cycle, plus the gap."""
    train = train.copy(); test = test.copy()
    train["RUL"] = train.groupby("unit").cycle.transform("max") - train.cycle
    last = test.groupby("unit").cycle.transform("max")
    test["RUL"] = test.unit.map(dict(zip(sorted(test.unit.unique()), rul_last))) + (last - test.cycle)
    for df in (train, test):
        df["RUL_capped"] = df.RUL.clip(upper=cap)
    return train, test


def fit_conditions(train):
    """Find the flight conditions from the 3 settings (altitude, Mach, throttle).
    n = number of distinct settings after rounding: 1 for FD001/FD003 (no k-means), 6 for FD002/FD004.
    The settings are standardized first, so altitude (range 42) and throttle (range 40) do not drown
    Mach (range 0.84) in the distance. On C-MAPSS this gives the same groups as without scaling
    (adjusted Rand index 1.0), but it stays correct for conditions that differ in Mach only.
    k = n, counted from the data, so a new condition in the retraining data gets its own group."""
    n = len(train[C.SETTINGS].round(0).drop_duplicates())
    if n <= 1:
        return None
    return make_pipeline(StandardScaler(), KMeans(n_clusters=n, n_init=10, random_state=0)).fit(train[C.SETTINGS].to_numpy())


def conditions(df, km):
    return np.zeros(len(df), dtype=int) if km is None else km.predict(df[C.SETTINGS].to_numpy())


def select_sensors(train, cond, tol=1e-3):
    """Keep a sensor only if it varies within every condition (std > tol and > 2 distinct values)."""
    g = train.assign(cond=cond).groupby("cond")[C.SENSORS]
    std, nun = g.std().min(), g.nunique().min()
    return [s for s in C.SENSORS if std[s] > tol and nun[s] > 2]


class Scaler:
    """Z-score per operating condition, with training statistics only."""
    def __init__(self, train, cond, sensors):
        g = train.assign(cond=cond).groupby("cond")[sensors]
        self.mean, self.std = g.mean(), g.std().replace(0, 1)
        self.sensors = sensors

    def __call__(self, df, cond):
        x = df[self.sensors].to_numpy(dtype=float)
        c = np.clip(cond, 0, len(self.mean) - 1)
        return (x - self.mean.to_numpy()[c]) / self.std.to_numpy()[c]


def ema_per_engine(x, units, alpha=C.EMA_ALPHA):
    out = np.empty_like(x)
    for u in np.unique(units):
        m = units == u
        out[m] = pd.DataFrame(x[m]).ewm(alpha=alpha).mean().to_numpy()
    return out


def windows_per_row(x, units, w=C.WINDOW):
    """A window ending at every row, front-padded with the engine's first row (causal)."""
    out = np.empty((len(x), w, x.shape[1]), dtype=np.float32)
    for u in np.unique(units):
        idx = np.where(units == u)[0]
        a = x[idx]
        pad = np.vstack([np.repeat(a[:1], w - 1, 0), a])
        out[idx] = sliding_window_view(pad, (w, a.shape[1]))[:, 0]
    return out


def window_features(X):
    """last, mean, std, min, max and least-squares slope over the window, per sensor."""
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = (X * t[None, :, None]).sum(1) / (t ** 2).sum()
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), X.min(1), X.max(1), slope], axis=1)


def feature_names(sensors):
    return [f"{s}_{k}" for k in ("last", "mean", "std", "min", "max", "slope") for s in sensors]


class Pipeline:
    """Everything fitted on the training file of one subset; applied unchanged to any stream."""
    def __init__(self, train, alpha=C.EMA_ALPHA):
        self.alpha = alpha
        self.km = fit_conditions(train)
        cond = conditions(train, self.km)
        self.sensors = select_sensors(train, cond)
        self.scaler = Scaler(train, cond, self.sensors)

    def transform(self, df):
        """Rows sorted by unit and cycle -> (windows for every row, smoothed values)."""
        z = self.scaler(df, conditions(df, self.km))
        s = ema_per_engine(z, df.unit.to_numpy(), getattr(self, "alpha", C.EMA_ALPHA))
        return windows_per_row(s, df.unit.to_numpy()), s


def training_set(pipe, train):
    """Full windows only (as in compare_models.py): rows with at least 30 flights of history."""
    W, _ = pipe.transform(train)
    full = train.groupby("unit").cumcount().to_numpy() >= C.WINDOW - 1
    return W[full], train.RUL_capped.to_numpy()[full], train.unit.to_numpy()[full]


def last_windows(pipe, test):
    W, _ = pipe.transform(test)
    last = (test.groupby("unit").cycle.transform("max") == test.cycle).to_numpy()
    return W[last], test.RUL.to_numpy()[last], test.unit.to_numpy()[last]