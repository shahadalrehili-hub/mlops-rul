"""A published, pre-trained RUL model used as the deployed ('existing') model: FELA-PdM by Lowdown Labs.

Source: https://huggingface.co/lowdown-labs/fela-pdm (research preview, CC BY-NC 4.0 + Hippocratic 3.0).
Files needed in one folder: modeling.py, config.json, cmapss_FD001.safetensors.

What the model expects (from its model card, confirmed by the acceptance test below):
  the 14 informative sensors (s2 s3 s4 s7 s8 s9 s11 s12 s13 s14 s15 s17 s20 s21, in this order), raw values,
  min-max scaled with the FD001 training minimum and maximum, the last 30 flights -> shape (1, 30, 14).
Documentation defect found: the card says the output is remaining cycles; it is RUL / 125, so we multiply
by 125.

Acceptance test: score the official FD001 test set the published way (last 30 flights per engine, truth
capped at 125) and compare with the published RMSE 11.16 and PHM08 score 192.
"""
import importlib.util
import sys
import json
import numpy as np
import torch
from . import config as C, data as D, models as M

S14 = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
PUBLISHED = dict(FD001_rmse=11.16, FD001_score=192)


class Fela:
    name = "FELA-PdM"

    def __init__(self, folder, train):
        spec = importlib.util.spec_from_file_location("fela_modeling", f"{folder}/modeling.py")
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
        self.net = mod.load_model(str(folder), variant="cmapss_FD001")
        self.lo, self.hi = train[S14].min().to_numpy(float), train[S14].max().to_numpy(float)

    def _windows(self, df):
        x = (df[S14].to_numpy(float) - self.lo) / (self.hi - self.lo + 1e-6)
        return D.windows_per_row(x, df.unit.to_numpy(), C.WINDOW)        # front-padded, causal

    def predict_windows(self, W, batch=4096):
        out = []
        with torch.no_grad():
            for i in range(0, len(W), batch):
                out.append(self.net(torch.as_tensor(W[i:i + batch], dtype=torch.float32)).numpy())
        return np.concatenate(out) * C.RUL_CAP                           # model returns RUL / 125

    def predict_df(self, df):
        """Rows sorted by unit and cycle -> one prediction per row."""
        return self.predict_windows(self._windows(df))


def acceptance(data_dir, fela, out):
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        tr, te, rul = D.load(data_dir, fd); _, te = D.add_rul(tr, te, rul)
        W = fela._windows(te); last = (te.groupby("unit").cycle.transform("max") == te.cycle).to_numpy()
        raw = fela.predict_windows(W[last]) / C.RUL_CAP; p = raw * C.RUL_CAP
        yt = te.RUL.to_numpy()[last]; yc = np.minimum(yt, C.RUL_CAP)
        res[fd] = dict(rmse=round(M.rmse(yc, p), 2), mae=round(float(np.mean(np.abs(p - yc))), 2),
                       nasa=round(M.nasa_score(yc, p), 0), rmse_uncapped=round(M.rmse(yt, p), 2),
                       raw_output_range=[round(float(raw.min()), 3), round(float(raw.max()), 3)])
    res["published"] = PUBLISHED
    res["reproduced"] = bool(abs(res["FD001"]["rmse"] - PUBLISHED["FD001_rmse"]) < 0.05
                             and abs(res["FD001"]["nasa"] - PUBLISHED["FD001_score"]) < 1)
    res["defect"] = "model card says the output is remaining cycles; raw output is RUL/125 (range 0-1), multiplied by 125 here"
    res["note"] = "FD002, FD003 and FD004 scored with the FD001 head, unchanged, as for our own models"
    (out / "fela_acceptance.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res