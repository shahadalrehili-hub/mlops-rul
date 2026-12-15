import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from . import config as C, data as D

CV_FOLDS = 5
VAL_CUTS = 20
PHASES = [(">125", 126, np.inf), ("76-125", 76, 125), ("31-75", 31, 75), ("0-30", 0, 30)]


def rmse(y, p):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def r2(y, p):
    y = np.asarray(y, dtype=float)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def nasa_score(y, p):
    d = p - y
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def split(groups, seed):
    gss = GroupShuffleSplit(1, test_size=C.VAL_FRACTION, random_state=seed)
    return next(gss.split(groups, groups, groups))


def leak_free_pipeline(train, seed, alpha, cycle=C.USE_CYCLE):
    full = train.groupby("unit").cumcount().to_numpy() >= C.WINDOW - 1
    g = train.unit.to_numpy()[full]
    _, va = split(g, seed)
    val_units = np.unique(g[va])
    return D.Pipeline(train[~train.unit.isin(val_units)], alpha=alpha, cycle=cycle)


def truncated_points(y, g, va, seed, cuts=VAL_CUTS):
    rng = np.random.default_rng(1000 + seed)
    out = []
    for u in np.unique(g[va]):
        rows = va[(g[va] == u) & (y[va] > 0)]
        out.append(rng.choice(rows, min(cuts, len(rows)), replace=False))
    return np.sort(np.concatenate(out))


def train_one(cls, X, y, g, seed):
    tr, va = split(g, seed)
    t0 = time.time()
    m = cls().fit(X[tr], y[tr], X[va], y[va], seed)
    m.train_seconds = time.time() - t0
    m.val_rmse_all = rmse(y[va], m.predict(X[va]))
    cut = truncated_points(y, g, va, seed)
    m.val_rmse = rmse(y[cut], m.predict(X[cut]))
    m.val_idx = va
    return m


def evaluate(model, X, y_true):
    p = model.predict(X)
    yc = np.minimum(y_true, C.RUL_CAP)
    scores = dict(rmse=rmse(yc, p), mae=float(np.mean(np.abs(p - yc))), nasa=nasa_score(yc, p),
                  r2=r2(yc, p), rmse_uncapped=rmse(y_true, p))
    return scores, p


def error_by_phase(p, y_true):
    yc = np.minimum(y_true, C.RUL_CAP)
    out = []
    for name, lo, hi in PHASES:
        k = (y_true >= lo) & (y_true <= hi)
        if not k.any():
            out.append(dict(phase=name, engines=0, rmse=np.nan, mae=np.nan, bias=np.nan))
            continue
        e = p[k] - yc[k]
        out.append(dict(phase=name, engines=int(k.sum()), rmse=rmse(yc[k], p[k]),
                        mae=float(np.mean(np.abs(e))), bias=float(np.mean(e))))
    return out


def deploy(cls, train, alpha, seed=0, folds=CV_FOLDS, cycle=C.USE_CYCLE):
    units = np.array(sorted(train.unit.unique()))
    perm = np.random.default_rng(seed).permutation(units)
    fold_of = {u: i % folds for i, u in enumerate(perm)}
    scores, trees, oof = [], [], []
    for k in range(folds):
        held = [u for u in units if fold_of[u] == k]
        pipe_k = D.Pipeline(train[~train.unit.isin(held)], alpha=alpha, cycle=cycle)
        X, y, g = D.training_set(pipe_k, train)
        va = np.where(np.isin(g, held))[0]
        tr = np.where(~np.isin(g, held))[0]
        m = cls().fit(X[tr], y[tr], X[va], y[va], seed)
        cut = truncated_points(y, g, va, seed + k)
        scores.append(rmse(y[cut], m.predict(X[cut])))
        trees.append(m.n_trees())
        oof.append(np.abs(m.predict(X[va]) - y[va]))

    n_trees = int(round(np.mean(trees)))
    pipe = D.Pipeline(train, alpha=alpha, cycle=cycle)
    X, y, _ = D.training_set(pipe, train)
    t0 = time.time()
    final = cls().fit_fixed(X, y, n_trees, seed)
    final.train_seconds = time.time() - t0

    cv = dict(model=cls.name, folds=folds, cv_rmse_mean=float(np.mean(scores)),
              cv_rmse_sd=float(np.std(scores, ddof=1)), cv_rmse_per_fold=[round(float(s), 3) for s in scores],
              trees_per_fold=trees, n_trees=n_trees, trained_on="all %d training engines" % len(units))
    return final, pipe, cv, np.concatenate(oof)


def deploy_lgbm(train, alpha, seed=0, folds=CV_FOLDS, cycle=C.USE_CYCLE):
    return deploy(LGBM, train, alpha, seed, folds, cycle)


class LGBM:
    name = "LightGBM"
    ext = ".txt"

    def _model(self, n_trees, seed):
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=int(n_trees), learning_rate=0.03, num_leaves=31, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)

    def fit(self, Xtr, ytr, Xva, yva, seed):
        import lightgbm as lgb
        self.m = self._model(2000, seed)
        self.m.fit(D.window_features(Xtr), ytr, eval_set=[(D.window_features(Xva), yva)],
                   callbacks=[lgb.early_stopping(50, verbose=False)])
        self.history = None
        return self

    def fit_fixed(self, X, y, n_trees, seed):
        self.m = self._model(n_trees, seed)
        self.m.fit(D.window_features(X), y)
        self.history = None
        return self

    def n_trees(self):
        return int(self.m.booster_.best_iteration or self.m.n_estimators)

    def predict(self, X):
        return np.clip(self.m.predict(D.window_features(X)), 0, None)

    def save(self, path):
        self.m.booster_.save_model(str(path.with_suffix(".txt")))


class XGB:
    name = "XGBoost"
    ext = ".json"

    def _model(self, n_trees, seed, early_stop=None):
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=int(n_trees), learning_rate=0.03, max_depth=6, subsample=0.8,
                                colsample_bytree=0.8, tree_method="hist", random_state=seed,
                                early_stopping_rounds=early_stop, verbosity=0)

    def fit(self, Xtr, ytr, Xva, yva, seed):
        self.m = self._model(2000, seed, early_stop=50)
        self.m.fit(D.window_features(Xtr), ytr, eval_set=[(D.window_features(Xva), yva)], verbose=False)
        self.history = None
        return self

    def fit_fixed(self, X, y, n_trees, seed):
        self.m = self._model(n_trees, seed)
        self.m.fit(D.window_features(X), y, verbose=False)
        self.history = None
        return self

    def n_trees(self):
        best = getattr(self.m, "best_iteration", None)
        return int(best) + 1 if best is not None else int(self.m.n_estimators)

    def predict(self, X):
        return np.clip(self.m.predict(D.window_features(X)), 0, None)

    def save(self, path):
        self.m.save_model(str(path.with_suffix(".json")))


class LSTM:
    name = "LSTM"
    ext = ".pt"

    def fit(self, Xtr, ytr, Xva, yva, seed, max_epochs=150, patience=15):
        import torch
        import torch.nn as nn
        torch.manual_seed(seed)
        np.random.seed(seed)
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

        def T(a):
            return torch.tensor(a, dtype=torch.float32, device=self.dev)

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
            self.history.append(v)
            sched.step(v)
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
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                xb = torch.tensor(X[i:i + batch], dtype=torch.float32, device=self.dev)
                out.append(self.net(xb).cpu().numpy())
        return np.clip(np.concatenate(out) * C.RUL_CAP, 0, None)

    def save(self, path):
        import torch
        torch.save(self.net.state_dict(), path.with_suffix(".pt"))


TREE_MODELS = {LGBM.name: LGBM, XGB.name: XGB}
DEPLOYED_INFO = "deployed.json"


def save_deployed(model, pipe, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("deployed_model.*"):
        old.unlink()
    model.save(folder / "deployed_model")
    joblib.dump(pipe, folder / "pipeline_FD001.joblib")
    info = dict(model=model.name, file="deployed_model" + model.ext, pipeline="pipeline_FD001.joblib")
    (folder / DEPLOYED_INFO).write_text(json.dumps(info, indent=2), encoding="utf-8")


class Deployed:
    def __init__(self, folder):
        folder = Path(folder)
        info = json.loads((folder / DEPLOYED_INFO).read_text(encoding="utf-8"))
        self.name = info["model"]
        self.pipe = joblib.load(folder / info["pipeline"])
        path = str(folder / info["file"])
        if self.name == "LightGBM":
            import lightgbm as lgb
            self.m = lgb.Booster(model_file=path)
        elif self.name == "XGBoost":
            import xgboost as xgb
            self.m = xgb.XGBRegressor()
            self.m.load_model(path)
        else:
            raise ValueError(f"loading a deployed {self.name} model is not supported")

    def predict(self, W):
        return np.clip(self.m.predict(D.window_features(W)), 0, None)

    def predict_df(self, df):
        return self.predict(self.pipe.transform(df)[0])


def load_deployed(folder):
    return Deployed(folder)


class OnPipeline:
    def __init__(self, model, pipe, name):
        self.m, self.pipe, self.name = model, pipe, name

    def predict_df(self, df):
        return self.m.predict(self.pipe.transform(df)[0])