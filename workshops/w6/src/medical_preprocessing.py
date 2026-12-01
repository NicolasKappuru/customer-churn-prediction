"""Medical data handling for PhysioNet/CinC Challenge 2012 (Workshop 6).

Pipeline (raw files -> model inputs):

1. ``load_raw``: one CSV per ICU stay (``Time, Parameter, Value``) -> long table.
2. ``fix_units`` and ``apply_ranges``: unit fixes (pH stored x100, FiO2 in %,
   Temp in Fahrenheit) and physiological ranges; implausible values -> missing.
3. ``merge_blood_pressure``: invasive and non-invasive pressures in one channel.
4. ``hourly_grid``: 48 hourly bins (last value of the hour; Urine is summed).
5. ``build_sequences``: value (forward-filled, standardised), mask and
   hours-since-last-measurement per series, plus static channels. This is the
   KKBox daily tensor of Workshop 2 with hours instead of days.
6. ``build_tabular``: one row per stay with KKBox-style aggregates (last, min,
   max, mean, trend, count, recency), the analogue of the 59 W1 features.

Every statistic (medians, means, standard deviations) is fitted on the ``fit``
partition only and reused for the other partitions, as in Workshops 1 and 2.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .constants import (
    BP_PAIRS, CACHE_DIR, DATA_DIR, DATASET_ZIP, DEV_SETS, ICU_TYPES, LEAKY_COLUMNS, LOG_SERIES,
    N_HOURS, RAW_SERIES, SEED, SERIES, SPLIT_SHARES, STATIC, SUM_SERIES, TARGET,
    TEST_SET, VALID_RANGES,
)

# ---------------------------------------------------------------------------
# 1. Raw records
# ---------------------------------------------------------------------------

def _read_record(path):
    df = pd.read_csv(path)
    minutes = df["Time"].str.split(":", expand=True).astype(int)
    df["minute"] = minutes[0] * 60 + minutes[1]
    record_id = int(df.loc[df["Parameter"] == "RecordID", "Value"].iloc[0])
    df = df[df["Parameter"] != "RecordID"].dropna(subset=["Parameter"])
    df["RecordID"] = record_id
    return df[["RecordID", "minute", "Parameter", "Value"]]


def ensure_dataset(data_dir=DATA_DIR, archive=DATASET_ZIP):
    """Extract the versioned ``dataset/physionet2012.zip`` if the raw files are missing.

    The repository keeps one compressed copy of PhysioNet 2012 (23 MB instead of
    12,003 text files). The extracted folder lives under ``workshops/data/``,
    which is gitignored, so extraction never pollutes ``git status``.
    """
    data_dir = Path(data_dir)
    expected = [data_dir / f"set-{s}" for s in (*DEV_SETS, TEST_SET)]
    expected += [data_dir / f"Outcomes-{s}.txt" for s in (*DEV_SETS, TEST_SET)]
    if all(p.exists() for p in expected):
        return data_dir
    if not archive.exists():
        raise FileNotFoundError(
            f"PhysioNet 2012 not found in {data_dir} and {archive} is missing. Download sets "
            "A, B, C and Outcomes from https://physionet.org/content/challenge-2012/1.0.0/."
        )
    print(f"Extracting {archive.name} -> {data_dir} (first run only)...")
    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(data_dir)
    return data_dir


def load_raw(set_name, data_dir=DATA_DIR):
    """Long table of one set: ``RecordID, set, minute, Parameter, Value``."""
    files = sorted((data_dir / f"set-{set_name}").glob("*.txt"))
    if not files:
        raise FileNotFoundError(
            f"No records in {data_dir / f'set-{set_name}'}. Extract set-{set_name}.tar.gz "
            "from https://physionet.org/content/challenge-2012/1.0.0/ first."
        )
    long = pd.concat([_read_record(f) for f in files], ignore_index=True)
    long["set"] = set_name
    return long


def load_outcomes(set_name, data_dir=DATA_DIR):
    out = pd.read_csv(data_dir / f"Outcomes-{set_name}.txt")
    out["set"] = set_name
    return out


def load_all(data_dir=DATA_DIR, use_cache=True):
    """Raw long table and outcomes for sets A, B and C (cached as Parquet)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    long_path, out_path = CACHE_DIR / "raw_long.parquet", CACHE_DIR / "outcomes.parquet"
    if use_cache and long_path.exists() and out_path.exists():
        return pd.read_parquet(long_path), pd.read_parquet(out_path)
    ensure_dataset(data_dir)
    sets = (*DEV_SETS, TEST_SET)
    long = pd.concat([load_raw(s, data_dir) for s in sets], ignore_index=True)
    outcomes = pd.concat([load_outcomes(s, data_dir) for s in sets], ignore_index=True)
    long.to_parquet(long_path, index=False)
    outcomes.to_parquet(out_path, index=False)
    return long, outcomes


# ---------------------------------------------------------------------------
# 2-3. Cleaning
# ---------------------------------------------------------------------------

def fix_units(long):
    """Unit errors seen in the EDA. Returns a copy and a count per fix."""
    long = long.copy()
    p, v = long["Parameter"], long["Value"]
    fixes = {
        # pH recorded without decimal point (e.g. 735 -> 7.35)
        "pH x100": (p == "pH") & v.between(650, 800),
        # FiO2 recorded as percentage (e.g. 50 -> 0.50)
        "FiO2 %": (p == "FiO2") & v.between(21, 100),
        # Temperature in Fahrenheit
        "Temp F": (p == "Temp") & v.between(80, 113),
    }
    long.loc[fixes["pH x100"], "Value"] = v[fixes["pH x100"]] / 100
    long.loc[fixes["FiO2 %"], "Value"] = v[fixes["FiO2 %"]] / 100
    long.loc[fixes["Temp F"], "Value"] = (v[fixes["Temp F"]] - 32) * 5 / 9
    return long, {k: int(m.sum()) for k, m in fixes.items()}


def apply_ranges(long):
    """Drop values outside ``VALID_RANGES`` (and the -1 missing code)."""
    missing_code = long["Value"] == -1   # documented missing code of the dataset
    n_missing_code = long[missing_code].groupby("Parameter").size().rename("missing_code")
    long = long[~missing_code]
    lo = long["Parameter"].map({k: r[0] for k, r in VALID_RANGES.items()})
    hi = long["Parameter"].map({k: r[1] for k, r in VALID_RANGES.items()})
    has_range = lo.notna()
    ok = ~has_range | long["Value"].between(lo, hi)
    # Gender and ICUType have no range but use -1 for missing
    ok &= ~((long["Parameter"] == "Gender") & ~long["Value"].isin([0, 1]))
    removed = long[~ok].groupby("Parameter").size().rename("removed")
    return long[ok].copy(), removed, n_missing_code


def merge_blood_pressure(long):
    """Invasive pressure when measured, non-invasive otherwise; adds ``InvasiveBP``."""
    long = long.copy()
    invasive = long[long["Parameter"].isin(BP_PAIRS.keys())]
    inv_keys = set(zip(invasive["RecordID"], invasive["minute"], invasive["Parameter"]))
    rename = {ni: inv for inv, ni in BP_PAIRS.items()}
    ni_mask = long["Parameter"].isin(rename.keys())
    target = long.loc[ni_mask, "Parameter"].map(rename)
    # drop a non-invasive reading when the invasive one exists at the same minute
    dup = [(r, m, t) in inv_keys for r, m, t in
           zip(long.loc[ni_mask, "RecordID"], long.loc[ni_mask, "minute"], target)]
    long.loc[ni_mask, "Parameter"] = target
    long = long.drop(index=long.index[ni_mask][np.asarray(dup, dtype=bool)])
    return long


def clean(long):
    """Full medical cleaning. Returns the cleaned table and a report dict."""
    long, unit_fixes = fix_units(long)
    n_before = len(long)
    long, removed, missing_code = apply_ranges(long)
    n_ni = long["Parameter"].isin(BP_PAIRS.values()).sum()
    long = merge_blood_pressure(long)
    report = {"rows_raw": int(n_before), "unit_fixes": unit_fixes,
              "missing_code_-1": {k: int(v) for k, v in missing_code.items()},
              "removed_out_of_range": {k: int(v) for k, v in removed.items()},
              "non_invasive_bp_rows": int(n_ni),
              "rows_clean": int(len(long))}
    return long, report


# ---------------------------------------------------------------------------
# Static descriptors and splits
# ---------------------------------------------------------------------------

def static_table(long, outcomes):
    """One row per stay: descriptors at admission, set and label."""
    first = (long[long["Parameter"].isin(STATIC) & (long["minute"] == 0)]
             .pivot_table(index="RecordID", columns="Parameter", values="Value", aggfunc="last"))
    static = outcomes.set_index("RecordID")[["set", TARGET, *LEAKY_COLUMNS, "SAPS-I", "SOFA"]]
    static = static.join(first.reindex(columns=list(STATIC)))
    static["ICUType"] = static["ICUType"].astype("Int64")
    return static


def make_splits(static, seed=SEED):
    """fit / stop / tune from sets A+B (stratified), test = set C."""
    dev = static[static["set"].isin(DEV_SETS)]
    fit_ids, rest = train_test_split(
        dev.index, train_size=SPLIT_SHARES["fit"], stratify=dev[TARGET], random_state=seed)
    share_stop = SPLIT_SHARES["stop"] / (SPLIT_SHARES["stop"] + SPLIT_SHARES["tune"])
    stop_ids, tune_ids = train_test_split(
        rest, train_size=share_stop, stratify=dev.loc[rest, TARGET], random_state=seed)
    split = pd.Series("test", index=static.index, name="split")
    split[fit_ids], split[stop_ids], split[tune_ids] = "fit", "stop", "tune"
    return split


# ---------------------------------------------------------------------------
# 4. Hourly grid
# ---------------------------------------------------------------------------

def hourly_grid(long, ids, series=SERIES):
    """Arrays ``values (N, 48, S)`` (NaN = not measured) and ``counts (N, 48, S)``."""
    ts = long[long["Parameter"].isin(series) & long["RecordID"].isin(ids)].copy()
    ts["hour"] = (ts["minute"] // 60).clip(0, N_HOURS - 1)
    row = pd.Index(ids).get_indexer(ts["RecordID"])
    col = pd.Index(series).get_indexer(ts["Parameter"])
    ts = ts.assign(row=row, col=col).sort_values(["row", "col", "minute"])

    values = np.full((len(ids), N_HOURS, len(series)), np.nan, dtype=np.float32)
    counts = np.zeros((len(ids), N_HOURS, len(series)), dtype=np.float32)
    grouped = ts.groupby(["row", "hour", "col"])["Value"]
    last = grouped.last()
    total = grouped.sum()
    n = grouped.size()
    r, h, c = (np.asarray(last.index.get_level_values(i)) for i in range(3))
    values[r, h, c] = last.to_numpy()
    for s in SUM_SERIES:
        if s in series:
            k = list(series).index(s)
            sel = c == k
            values[r[sel], h[sel], k] = total.to_numpy()[sel]
    counts[r, h, c] = n.to_numpy()
    return values, counts


# ---------------------------------------------------------------------------
# 5. Sequence tensor
# ---------------------------------------------------------------------------

@dataclass
class SequenceScaler:
    """Per-series statistics fitted on ``fit`` (observed hours only)."""
    series: tuple
    log_series: tuple
    median: dict = field(default_factory=dict)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    static_stats: dict = field(default_factory=dict)

    def transform_values(self, values):
        out = values.copy()
        for k, s in enumerate(self.series):
            if s in self.log_series:
                out[..., k] = np.log1p(out[..., k])
        return out

    def fit(self, values, static):
        tv = self.transform_values(values)
        for k, s in enumerate(self.series):
            obs = tv[..., k][~np.isnan(tv[..., k])]
            self.median[s] = float(np.median(obs)) if obs.size else 0.0
            self.mean[s] = float(obs.mean()) if obs.size else 0.0
            self.std[s] = float(obs.std()) if obs.size > 1 and obs.std() > 0 else 1.0
        for col in ("Age", "Height"):
            x = static[col].astype(float)
            self.static_stats[col] = {"mean": float(x.mean()), "std": float(x.std()),
                                      "median": float(x.median())}
        return self

    def to_json(self, path):
        path.write_text(json.dumps(self.__dict__, indent=2))


def static_channels(static, scaler):
    """Age and height (standardised + missing flag), gender, ICU type one-hot."""
    cols = {}
    for c in ("Age", "Height"):
        st = scaler.static_stats[c]
        x = static[c].astype(float)
        cols[f"{c}_missing"] = x.isna().astype(float)
        cols[c] = ((x.fillna(st["median"]) - st["mean"]) / st["std"])
    g = static["Gender"].astype(float)
    cols["Gender_missing"] = g.isna().astype(float)
    cols["Gender"] = g.fillna(0.5)
    for k in ICU_TYPES:
        cols[f"ICUType_{k}"] = (static["ICUType"] == k).astype(float)
    return pd.DataFrame(cols, index=static.index)


def build_sequences(values, scaler, static_feats, medical=True):
    """Model input ``(N, 48, C)`` and the channel names.

    ``medical=True``: value (standardised, forward-filled, fit-median before the
    first measurement) + mask + hours since last measurement, per series, and
    static channels repeated at every hour.
    ``medical=False`` (ablation A2): forward-filled standardised values only.
    """
    n, t, s = values.shape
    tv = scaler.transform_values(values)
    mask = ~np.isnan(tv)

    filled = pd.DataFrame(tv.transpose(0, 2, 1).reshape(n * s, t)).ffill(axis=1).to_numpy()
    filled = np.ascontiguousarray(filled.reshape(n, s, t).transpose(0, 2, 1))
    for k, name in enumerate(scaler.series):
        col = np.where(np.isnan(filled[..., k]), scaler.median[name], filled[..., k])
        filled[..., k] = (col - scaler.mean[name]) / scaler.std[name]
    filled = np.clip(filled, -6, 6).astype(np.float32)

    stat = np.repeat(static_feats.to_numpy(dtype=np.float32)[:, None, :], t, axis=1)
    if not medical:
        x = np.concatenate([filled, stat], axis=2)
        return x.astype(np.float32), list(scaler.series) + list(static_feats.columns)

    # hours since the last measurement (48 = never measured), scaled to [0, 1]
    hours = np.arange(t, dtype=np.float32)[None, :, None]
    last = np.where(mask, hours, np.nan)
    last = pd.DataFrame(last.transpose(0, 2, 1).reshape(n * s, t)).ffill(axis=1).to_numpy()
    last = last.reshape(n, s, t).transpose(0, 2, 1)
    delta = np.where(np.isnan(last), N_HOURS, hours - last) / N_HOURS

    x = np.concatenate([filled, mask.astype(np.float32), delta.astype(np.float32), stat], axis=2)
    names = ([f"{s}" for s in scaler.series] + [f"{s}_mask" for s in scaler.series]
             + [f"{s}_dt" for s in scaler.series] + list(static_feats.columns))
    return x.astype(np.float32), names


# ---------------------------------------------------------------------------
# 6. Tabular aggregates (W1-style features)
# ---------------------------------------------------------------------------

def build_tabular(values, counts, static, series=SERIES):
    """One row per stay. NaN marks 'never measured' (XGBoost handles it natively)."""
    hours = np.arange(N_HOURS)
    feats = {}
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for k, s in enumerate(series):
                v = values[..., k]
                obs = ~np.isnan(v)
                any_obs = obs.any(axis=1)
                last_idx = np.where(any_obs, N_HOURS - 1 - np.argmax(obs[:, ::-1], axis=1), -1)
                first_idx = np.where(any_obs, np.argmax(obs, axis=1), -1)
                rows = np.arange(len(v))
                feats[f"{s}_last"] = np.where(any_obs, v[rows, last_idx.clip(0)], np.nan)
                feats[f"{s}_first"] = np.where(any_obs, v[rows, first_idx.clip(0)], np.nan)
                feats[f"{s}_min"] = np.nanmin(v, axis=1)
                feats[f"{s}_max"] = np.nanmax(v, axis=1)
                feats[f"{s}_mean"] = np.nanmean(v, axis=1)
                # KKBox-style window trend: last 24 h minus first 24 h
                feats[f"{s}_trend"] = (np.nanmean(v[:, 24:], axis=1) - np.nanmean(v[:, :24], axis=1))
                # frequency and recency
                feats[f"{s}_count"] = counts[..., k].sum(axis=1)
                feats[f"{s}_hours_since_last"] = np.where(any_obs, (N_HOURS - 1) - last_idx, N_HOURS)
            urine = values[..., list(series).index("Urine")]
            feats["Urine_total"] = np.nansum(urine, axis=1)
    tab = pd.DataFrame(feats, index=static.index)
    tab["n_measurements"] = counts.sum(axis=(1, 2))
    tab["n_series_observed"] = (counts.sum(axis=1) > 0).sum(axis=1)
    tab["Age"] = static["Age"].astype(float)
    tab["Gender"] = static["Gender"].astype(float)
    tab["Height"] = static["Height"].astype(float)
    for k in ICU_TYPES:
        tab[f"ICUType_{k}"] = (static["ICUType"] == k).astype(float)
    # drop constant columns (e.g. MechVent min/max/trend, always 1 when present)
    keep = [c for c in tab.columns if tab[c].nunique(dropna=True) > 1]
    tab = tab[keep]
    assert not set(LEAKY_COLUMNS) & set(tab.columns), "leaky column in features"
    return tab


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def prepare(data_dir=DATA_DIR, use_cache=True, seed=SEED):
    """Run steps 1-6 and return a dict of arrays and tables (cached in ``cache/``)."""
    long, outcomes = load_all(data_dir, use_cache)
    cleaned, report = clean(long)
    static = static_table(cleaned, outcomes)   # -1 / implausible descriptors -> NaN
    split = make_splits(static, seed)
    ids = static.index.to_numpy()

    values, counts = hourly_grid(cleaned, ids)
    raw_values, _ = hourly_grid(long, ids, RAW_SERIES)  # naive grid for ablation A2

    fit = (split == "fit").to_numpy()
    scaler = SequenceScaler(SERIES, LOG_SERIES).fit(values[fit], static[fit])
    naive_scaler = SequenceScaler(RAW_SERIES, ()).fit(raw_values[fit], static[fit])
    stat = static_channels(static, scaler)
    x_med, names_med = build_sequences(values, scaler, stat, medical=True)
    x_naive, names_naive = build_sequences(raw_values, naive_scaler, stat, medical=False)
    tab = build_tabular(values, counts, static)
    return {
        "static": static, "split": split, "y": static[TARGET].to_numpy().astype(np.float32),
        "values": values, "counts": counts, "x_medical": x_med, "channels_medical": names_med,
        "x_naive": x_naive, "channels_naive": names_naive, "tabular": tab,
        "scaler": scaler, "report": report, "long_raw": long, "long_clean": cleaned,
    }
