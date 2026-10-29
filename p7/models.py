"""Two base-model candidates on the same windows and the same engine-level split.

LightGBM : tabular, on the 6 window statistics per sensor (84 features for FD001)
LSTM     : sequence model on the raw 30 x 14 window
Both use early stopping on the validation engines. Unlike compare_models.py, the LSTM gets a fair
setup: target scaled to [0, 1], up to 150 epochs, learning-rate schedule and gradient clipping.
"""
import time
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from . import config as C, data as D


def rmse(y, p):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def nasa_score(y, p):
    d = p - y   # late predictions (d > 0) cost more
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def split(groups, seed):
    gss = GroupShuffleSplit(1, test_size=C.VAL_FRACTION, random_state=seed)
    return next(gss.split(groups, groups, groups))


class LGBM:
    name = "LightGBM"

    def fit(self, Xtr, ytr, Xva, yva, seed):
        import lightgbm as lgb
        self.m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, random_state=seed, verbose=-1)
        self.m.fit(D.window_features(Xtr), ytr, eval_set=[(D.window_features(Xva), yva)],
                   callbacks=[lgb.early_stopping(50, verbose=False)])
        self.history = None
        return self

    def predict(self, X):
        return np.clip(self.m.predict(D.window_features(X)), 0, None)

    def save(self, path):
        self.m.booster_.save_model(str(path.with_suffix(".txt")))


class LSTM:
    name = "LSTM"

    def fit(self, Xtr, ytr, Xva, yva, seed, max_epochs=150, patience=15):
        import torch, torch.nn as nn
        torch.manual_seed(seed); np.random.seed(seed)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        f = Xtr.shape[2]

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.l = nn.LSTM(f, 64, num_layers=2, batch_first=True, dropout=0.2)
                s.h = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

            def forward(s, x):
                return s.h(s.l(x)[0][:, -1]).squeeze(1)

        self.net = Net().to(self.dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=self.dev)
        Xt, yt, Xv, yv = T(Xtr), T(ytr / C.RUL_CAP), T(Xva), T(yva / C.RUL_CAP)
        g = torch.Generator(device="cpu").manual_seed(seed)
        best, state, wait, self.history = 1e9, None, 0, []
        for ep in range(max_epochs):
            self.net.train()
            for i in torch.randperm(len(Xt), generator=g).split(256):
                opt.zero_grad()
                loss = ((self.net(Xt[i]) - yt[i]) ** 2).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(((self.net(Xv) - yv) ** 2).mean().sqrt()) * C.RUL_CAP
            self.history.append(v); sched.step(v)
            if v < best - 1e-3:
                best, wait = v, 0
                state = {k: x.detach().clone() for k, x in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
        self.net.load_state_dict(state)
        return self

    def predict(self, X, batch=4096):
        import torch
        self.net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                out.append(self.net(torch.tensor(X[i:i + batch], dtype=torch.float32, device=self.dev)).cpu().numpy())
        return np.clip(np.concatenate(out) * C.RUL_CAP, 0, None)

    def save(self, path):
        import torch
        torch.save(self.net.state_dict(), path.with_suffix(".pt"))


def evaluate(model, X, y_true):
    p = model.predict(X); yc = np.minimum(y_true, C.RUL_CAP)
    return dict(rmse=rmse(yc, p), mae=float(np.mean(np.abs(p - yc))), nasa=nasa_score(yc, p),
                rmse_uncapped=rmse(y_true, p)), p


class OnPipeline:
    """Our trained model + its own preprocessing, so the monitors can use a differently smoothed view."""
    def __init__(self, model, pipe, name):
        self.m, self.pipe, self.name = model, pipe, name

    def predict_df(self, df):
        return self.m.predict(self.pipe.transform(df)[0])


VAL_CUTS = 20   # cut points per validation engine


def truncated_points(y, g, va, seed, cuts=VAL_CUTS):
    """Validation that mimics the NASA test protocol: each validation engine is cut at random flights
    (as the test engines were) and scored only at the cut, i.e. one prediction per cut, not every flight."""
    rng = np.random.default_rng(1000 + seed); out = []
    for u in np.unique(g[va]):
        rows = va[(g[va] == u) & (y[va] > 0)]                 # windows ending before failure
        out.append(rng.choice(rows, min(cuts, len(rows)), replace=False))
    return np.sort(np.concatenate(out))


def train_one(cls, X, y, g, seed):
    tr, va = split(g, seed)
    t0 = time.time()
    m = cls().fit(X[tr], y[tr], X[va], y[va], seed)           # early stopping on all validation windows
    m.train_seconds = time.time() - t0
    m.val_rmse_all = rmse(y[va], m.predict(X[va]))           # every flight of the validation engines
    cut = truncated_points(y, g, va, seed)
    m.val_rmse = rmse(y[cut], m.predict(X[cut]))              # test-like: used to choose
    m.val_idx = va
    return m
