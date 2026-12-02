"""Tabular preprocessor of W4 (w4/src/autoencoder/preprocessor.py), fitted on ``fit``.

Numeric: median imputation -> signed log1p on skewed columns (|skew| > 1) ->
quantile clip [0.1%, 99.9%] -> standardisation; constant columns are dropped.
Categorical: integer vocabulary (0 = missing / unseen), one-hot inside the model.
Categories are normalised to int so 13 (export) and 13.0 (environment) match.
"""

import numpy as np
import pandas as pd
import torch

SKEWNESS_THRESHOLD = 1.0
CLIP_LOW, CLIP_HIGH = 0.001, 0.999


def _cat_values(series):
    out = []
    for v in series.astype(object):
        out.append(int(v) if pd.notna(v) and np.isfinite(float(v)) else "__MISSING__")
    return out


class TabularPreprocessor:
    def __init__(self, numeric_cols, categorical_cols):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)

    def _num(self, frame):
        arr = frame[self.numeric_cols].to_numpy(dtype=np.float64)
        arr[~np.isfinite(arr)] = np.nan
        return arr

    def fit(self, frame):
        raw = self._num(frame)
        self.medians = np.nanmedian(raw, axis=0)
        filled = np.where(np.isfinite(raw), raw, self.medians)
        skew = pd.DataFrame(filled).skew().to_numpy()
        self.log_mask = np.abs(skew) > SKEWNESS_THRESHOLD
        logged = filled.copy()
        logged[:, self.log_mask] = np.sign(filled[:, self.log_mask]) * np.log1p(np.abs(filled[:, self.log_mask]))
        self.clip_lo = np.quantile(logged, CLIP_LOW, axis=0)
        self.clip_hi = np.quantile(logged, CLIP_HIGH, axis=0)
        clipped = np.clip(logged, self.clip_lo, self.clip_hi)
        self.mean = clipped.mean(axis=0)
        std = clipped.std(axis=0)
        self.keep = std > 0                                   # constant columns are dropped
        self.std = np.where(std > 0, std, 1.0)
        self.vocabs = []
        for col in self.categorical_cols:
            vocab = {"__MISSING__": 0}
            for v in sorted(v for v in set(_cat_values(frame[col])) if v != "__MISSING__"):
                vocab[v] = len(vocab)
            self.vocabs.append(vocab)
        return self

    def transform(self, frame):
        """Return (x_num float32 tensor, x_cat int64 tensor)."""
        arr = self._num(frame)
        arr = np.where(np.isfinite(arr), arr, self.medians)
        arr[:, self.log_mask] = np.sign(arr[:, self.log_mask]) * np.log1p(np.abs(arr[:, self.log_mask]))
        arr = (np.clip(arr, self.clip_lo, self.clip_hi) - self.mean) / self.std
        x_num = torch.tensor(arr[:, self.keep].astype(np.float32))
        x_cat = torch.tensor(np.stack([
            np.array([vocab.get(v, 0) for v in _cat_values(frame[col])], dtype=np.int64)
            for col, vocab in zip(self.categorical_cols, self.vocabs)
        ], axis=1))
        return x_num, x_cat

    @property
    def numeric_dim(self):
        return int(self.keep.sum())

    @property
    def cat_cardinalities(self):
        return tuple(len(v) for v in self.vocabs)

    @property
    def numeric_kept(self):
        return [c for c, k in zip(self.numeric_cols, self.keep) if k]

    def state_dict(self):
        return {"numeric_cols": self.numeric_cols, "categorical_cols": self.categorical_cols,
                "medians": self.medians.tolist(), "log_mask": self.log_mask.tolist(),
                "clip_lo": self.clip_lo.tolist(), "clip_hi": self.clip_hi.tolist(),
                "mean": self.mean.tolist(), "std": self.std.tolist(), "keep": self.keep.tolist(),
                "vocabs": [{str(k): v for k, v in vocab.items()} for vocab in self.vocabs]}

    @classmethod
    def from_state_dict(cls, s):
        obj = cls(s["numeric_cols"], s["categorical_cols"])
        for key in ("medians", "clip_lo", "clip_hi", "mean", "std"):
            setattr(obj, key, np.asarray(s[key]))
        obj.log_mask = np.asarray(s["log_mask"], dtype=bool)
        obj.keep = np.asarray(s["keep"], dtype=bool)
        obj.vocabs = [{(k if k == "__MISSING__" else int(k)): v for k, v in vocab.items()} for vocab in s["vocabs"]]
        return obj
