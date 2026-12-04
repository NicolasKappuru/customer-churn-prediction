"""Manual-segment customers of the W1 tabular export with the judge's 48 features."""

import numpy as np
import pandas as pd

from .config import EXPORT_CANDIDATES, FEATURES, SPLIT_PATH

TREND_FEATURES = ("trend_songs", "trend_secs", "trend_ratio100", "trend_ratio25")
_TREND_INPUTS = ("last_sum_total_songs", "last_second_sum_total_songs",
                 "sum_last_month_total_secs", "sum_last_second_month_total_secs",
                 "last_ratio_100", "last_second_ratio_100", "last_ratio_25", "last_second_ratio_25")


def export_dir():
    for path in EXPORT_CANDIDATES:
        if (path / "train_feb.parquet").exists():
            return path
    raise FileNotFoundError(f"W1 tabular export not found in {EXPORT_CANDIDATES}")


def add_trends(frame):
    """Trend features exactly as w1/src/data_processing/user_logs/monthly.py."""
    frame["trend_songs"] = frame["last_sum_total_songs"] / (frame["last_second_sum_total_songs"] + 1)
    frame["trend_secs"] = frame["sum_last_month_total_secs"] / (frame["sum_last_second_month_total_secs"] + 1)
    frame["trend_ratio100"] = frame["last_ratio_100"] - frame["last_second_ratio_100"]
    frame["trend_ratio25"] = frame["last_ratio_25"] - frame["last_second_ratio_25"]
    return frame


def _read(path, cohort):
    import pyarrow.parquet as pq
    available = set(pq.ParquetFile(path / f"{cohort}.parquet").schema.names)
    cols = ["msno", "is_churn"] + [c for c in dict.fromkeys(FEATURES + list(_TREND_INPUTS)) if c in available]
    frame = pd.read_parquet(path / f"{cohort}.parquet", columns=cols)
    if not set(TREND_FEATURES) <= available:
        frame = add_trends(frame)
    return frame


def load_data():
    """Return {"frame", "split", "y", "export"}.

    ``frame``: train_feb rows then test rows (the row order of the W1 split),
    restricted later by the manual split indices. Each split part keeps all
    manual customers, churners included (the label is only used for diagnostics).
    """
    path = export_dir()
    frame = pd.concat([_read(path, "train_feb"), _read(path, "test")], ignore_index=True)
    split = np.load(SPLIT_PATH)
    parts = {k: split[k] for k in ("fit", "stop", "tune", "test")}
    return {"frame": frame, "split": parts, "y": frame["is_churn"].to_numpy(), "export": path}
