"""Save / load the prepared inputs so every script starts from the same cache."""

import json

import numpy as np
import pandas as pd

from .constants import CACHE_DIR, TARGET


def save_prepared(d):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_DIR / "prepared.npz", x_medical=d["x_medical"], x_naive=d["x_naive"],
        values=d["values"], counts=d["counts"],
    )
    static = d["static"].copy()
    static["split"] = d["split"]
    static.to_parquet(CACHE_DIR / "static.parquet")
    d["tabular"].to_parquet(CACHE_DIR / "tabular.parquet")
    (CACHE_DIR / "channels.json").write_text(json.dumps(
        {"medical": d["channels_medical"], "naive": d["channels_naive"]}, indent=1))
    d["scaler"].to_json(CACHE_DIR / "scaler.json")


class Prepared:
    """Lazy view of the cache: arrays, static table, tabular features, splits."""

    def __init__(self):
        if not (CACHE_DIR / "prepared.npz").exists():
            raise FileNotFoundError("Run `python 01_prepare_data.py` first.")
        arrays = np.load(CACHE_DIR / "prepared.npz")
        self.x_medical = arrays["x_medical"]
        self.x_naive = arrays["x_naive"]
        self.values = arrays["values"]
        self.counts = arrays["counts"]
        self.static = pd.read_parquet(CACHE_DIR / "static.parquet")
        self.tabular = pd.read_parquet(CACHE_DIR / "tabular.parquet")
        ch = json.loads((CACHE_DIR / "channels.json").read_text())
        self.channels_medical, self.channels_naive = ch["medical"], ch["naive"]
        self.split = self.static["split"].to_numpy()
        self.y = self.static[TARGET].to_numpy().astype(np.float32)
        self.ids = self.static.index.to_numpy()

    def idx(self, part):
        return np.flatnonzero(self.split == part)


PRED_DIR_NAME = "predictions"


def save_predictions(name, prepared, proba, meta=None):
    """One CSV per model: RecordID, split, y, proba (all 12,000 stays)."""
    from .constants import ARTIFACTS_DIR
    out = ARTIFACTS_DIR / PRED_DIR_NAME
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"RecordID": prepared.ids, "split": prepared.split,
                       "y": prepared.y.astype(int), "proba": np.asarray(proba, dtype=float)})
    df.to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    if meta is not None:
        (out / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str))
    return out / f"{name}.csv"


def load_predictions(name):
    from .constants import ARTIFACTS_DIR
    return pd.read_csv(ARTIFACTS_DIR / PRED_DIR_NAME / f"{name}.csv")
