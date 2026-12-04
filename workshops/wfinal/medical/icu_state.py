"""State of the ICU alert MDP, computed once from the Workshop 6 models.

The medical counterpart of the wfinal "DL-only" observation (p_churn + W2
trajectory + W4 latent). For every ICU stay and every decision hour
h in DECISION_HOURS (one decision every 6 h of the first 48 h) we compute, using
only the data measured before hour h:

    p_xgb   W1 XGBoost mortality risk (W6 ``M3_xgboost``) on W1-style aggregates
            rebuilt over the window [0, h)                    -> the "judge"
    p_gru   W2 GRU mortality risk (W6 ``W2_GRU_T0_frozen_s0``, best sequence
            model) on the hourly tensor truncated at h        -> the trajectory
    z       W4 AE latent code (W6 ``W4_AE``, 16 dims) of the same aggregates

W6 models are only read (``workshops/w6`` is never modified). Run
``workshops/w6/01_prepare_data.py`` once before; the result is cached in
``medical/cache/states.npz``.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MEDICAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MEDICAL_DIR.parents[2]
W6_DIR = PROJECT_ROOT / "workshops" / "w6"
CACHE = MEDICAL_DIR / "cache" / "states.npz"

DECISION_HOURS = (6, 12, 18, 24, 30, 36, 42, 48)
XGB_CHECKPOINT = W6_DIR / "checkpoints" / "tabular" / "M3_xgboost.joblib"
GRU_CHECKPOINT = W6_DIR / "checkpoints" / "sequence" / "W2_GRU_T0_frozen_s0.pt"
AE_CHECKPOINT = W6_DIR / "checkpoints" / "autoencoders" / "W4_AE.pt"

# Clinical context the clinician agent sees (W1 aggregates at the decision hour): the
# analogue of the 48 XGBoost features the KKBox customer agent sees about itself.
CLIN_COLS = (
    *(f"{s}_last" for s in ("GCS", "HR", "MAP", "SysABP", "DiasABP", "RespRate", "Temp", "BUN",
                            "Creatinine", "Lactate", "WBC", "Glucose", "Na", "K", "HCO3", "pH",
                            "PaO2", "FiO2", "Platelets", "Bilirubin", "HCT")),
    "Urine_total", "Age", "n_measurements", "Lactate_hours_since_last", "GCS_hours_since_last",
)
LAB_SERIES = ("Lactate", "BUN", "WBC", "Creatinine", "pH")   # "a lab was drawn recently"


def _w6():
    if str(W6_DIR) not in sys.path:
        sys.path.insert(0, str(W6_DIR))


def tabular_until(values: np.ndarray, counts: np.ndarray, static: pd.DataFrame, hour: int,
                  columns: list[str]) -> pd.DataFrame:
    """W6 ``build_tabular`` restricted to hours [0, hour): the features a clinician has at ``hour``.

    Same aggregates (last, first, min, max, mean, trend, count, hours since last); the
    trend compares the second half of the window with the first half (24 h / 24 h at
    hour 48, exactly as in W6) and the recency is measured from ``hour``.
    """
    _w6()
    from src.constants import ICU_TYPES, N_HOURS, SERIES

    v_all, c_all = values[:, :hour], counts[:, :hour]
    half = max(hour // 2, 1)
    feats = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for k, s in enumerate(SERIES):
            v = v_all[..., k]
            obs = ~np.isnan(v)
            any_obs = obs.any(axis=1)
            last_idx = np.where(any_obs, hour - 1 - np.argmax(obs[:, ::-1], axis=1), -1)
            first_idx = np.where(any_obs, np.argmax(obs, axis=1), -1)
            rows = np.arange(len(v))
            feats[f"{s}_last"] = np.where(any_obs, v[rows, last_idx.clip(0)], np.nan)
            feats[f"{s}_first"] = np.where(any_obs, v[rows, first_idx.clip(0)], np.nan)
            feats[f"{s}_min"] = np.nanmin(v, axis=1)
            feats[f"{s}_max"] = np.nanmax(v, axis=1)
            feats[f"{s}_mean"] = np.nanmean(v, axis=1)
            feats[f"{s}_trend"] = np.nanmean(v[:, half:], axis=1) - np.nanmean(v[:, :half], axis=1)
            feats[f"{s}_count"] = c_all[..., k].sum(axis=1)
            feats[f"{s}_hours_since_last"] = np.where(any_obs, (hour - 1) - last_idx, N_HOURS)
        feats["Urine_total"] = np.nansum(v_all[..., list(SERIES).index("Urine")], axis=1)
    tab = pd.DataFrame(feats, index=static.index)
    tab["n_measurements"] = c_all.sum(axis=(1, 2))
    tab["n_series_observed"] = (c_all.sum(axis=1) > 0).sum(axis=1)
    for col in ("Age", "Gender", "Height"):
        tab[col] = static[col].astype(float)
    for k in ICU_TYPES:
        tab[f"ICUType_{k}"] = (static["ICUType"] == k).astype(float)
    return tab.reindex(columns=columns)


def build_states() -> dict[str, np.ndarray]:
    """Risk, trajectory and latent code of every stay at every decision hour."""
    _w6()
    import joblib
    import torch
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    from src.data import Prepared
    from src.constants import SERIES
    from src.models import GRUModel, TabularAE

    prep = Prepared()
    columns = list(prep.tabular.columns)
    fit = prep.idx("fit")
    n, n_dec = len(prep.ids), len(DECISION_HOURS)

    xgb = joblib.load(XGB_CHECKPOINT)
    gru_ck = torch.load(GRU_CHECKPOINT, map_location="cpu", weights_only=False)
    hp = gru_ck["hp"]
    gru = GRUModel(prep.x_medical.shape[2], hp["hidden_dim"], hp["layer_dim"])
    gru.load_state_dict(gru_ck["state_dict"])
    gru.eval()
    # W4 inputs exactly as in w6/04_autoencoders.features (fitted on the full 48 h of fit)
    imputer = SimpleImputer(strategy="median", add_indicator=True).fit(prep.tabular.iloc[fit])
    scaler = StandardScaler().fit(imputer.transform(prep.tabular.iloc[fit]))
    ae_ck = torch.load(AE_CHECKPOINT, map_location="cpu", weights_only=False)
    ae = TabularAE(scaler.n_features_in_, z_dim=ae_ck["z_dim"])
    ae.load_state_dict(ae_ck["state_dict"])
    ae.eval()

    p_xgb = np.zeros((n, n_dec), np.float32)
    p_gru = np.zeros((n, n_dec), np.float32)
    z = np.zeros((n, n_dec, ae_ck["z_dim"]), np.float32)
    clin = np.zeros((n, n_dec, len(CLIN_COLS)), np.float32)
    lab_recent = np.zeros((n, n_dec), np.float32)
    lab_idx = [list(SERIES).index(s) for s in LAB_SERIES]
    x_seq = torch.as_tensor(prep.x_medical)
    for j, hour in enumerate(DECISION_HOURS):
        tab = tabular_until(prep.values, prep.counts, prep.static, hour, columns)
        p_xgb[:, j] = xgb.predict_proba(tab)[:, 1]
        clin[:, j] = tab.reindex(columns=list(CLIN_COLS)).to_numpy(np.float32)
        lab_recent[:, j] = (prep.counts[:, max(hour - 6, 0):hour][..., lab_idx].sum(axis=(1, 2)) > 0)
        x_ae = np.clip(scaler.transform(imputer.transform(tab)), -6, 6).astype(np.float32)
        with torch.no_grad():
            z[:, j] = ae(torch.as_tensor(x_ae))[1].numpy()
            for i in range(0, n, 1000):
                p_gru[i:i + 1000, j] = torch.sigmoid(gru(x_seq[i:i + 1000, :hour])).squeeze(-1).numpy()
        print(f"  hour {hour:2d}: mean p_xgb {p_xgb[:, j].mean():.3f} | mean p_gru {p_gru[:, j].mean():.3f}",
              flush=True)

    static = prep.static
    y = prep.y.astype(np.int8)
    # Survival = days from ICU admission to death; the deadline (in hours) after which an
    # alert can no longer help. Survivors: no deadline.
    survival = static["Survival"].to_numpy(dtype=float)
    deadline = np.where(y == 1, np.where(survival > 0, survival * 24.0, 24.0), np.inf).astype(np.float32)
    saps = pd.read_csv(W6_DIR / "artifacts" / "predictions" / "B1_SAPS-I.csv").set_index("RecordID")
    states = {
        "record_id": prep.ids, "split": prep.split.astype(str), "y": y, "deadline": deadline,
        "p_xgb": p_xgb, "p_gru": p_gru, "z": z, "clin": clin, "lab_recent": lab_recent,
        "p_saps": saps.loc[prep.ids, "proba"].to_numpy(np.float32),
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **states)
    return states


def load_states(rebuild: bool = False) -> dict[str, np.ndarray]:
    """Cached states; ``z`` is standardised per dimension with ``fit`` statistics.

    The raw AE code has magnitudes around 5 while the risks live in [0, 1]: unscaled,
    it drowns the risk inputs, the same effect seen in the wfinal ablation (raw block
    + DL block -> DL ignored).
    """
    if rebuild or not CACHE.exists():
        print(f"Building ICU states -> {CACHE}")
        states = build_states()
    else:
        with np.load(CACHE, allow_pickle=False) as data:
            states = {k: data[k] for k in data.files}
    fit_z = states["z"][states["split"] == "fit"]
    mean, std = fit_z.mean(axis=(0, 1)), fit_z.std(axis=(0, 1)) + 1e-6
    states["z"] = ((states["z"] - mean) / std).astype(np.float32)
    # clinical context: keep raw values (rules of the clinician) + a standardised copy
    # (agent input; NaN = never measured -> 0 = the fit mean)
    fit_c = states["clin"][states["split"] == "fit"].reshape(-1, states["clin"].shape[2])
    c_mean, c_std = np.nanmean(fit_c, axis=0), np.nanstd(fit_c, axis=0) + 1e-6
    states["clin_norm"] = np.nan_to_num(np.clip((states["clin"] - c_mean) / c_std, -5, 5)).astype(np.float32)
    return states


if __name__ == "__main__":
    s = load_states(rebuild=True)
    for part in ("fit", "stop", "tune", "test"):
        m = s["split"] == part
        print(part, int(m.sum()), "stays | mortality", round(float(s["y"][m].mean()), 4))
