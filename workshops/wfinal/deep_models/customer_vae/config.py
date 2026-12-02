"""Paths, feature set and search space of the customer VAE (W4 architecture, wfinal data)."""

import json
from pathlib import Path

import torch

WFINAL_ROOT = Path(__file__).resolve().parents[2]
WORKSHOPS = WFINAL_ROOT.parent
W1_ROOT = WORKSHOPS / "w1"

# The judge of the environment (XGB_reweight) defines the 48 features.
JUDGE_CONFIG = W1_ROOT / "artifacts" / "sherlock_w1_manual_reweighting" / "run_config.json"
FEATURES: list[str] = json.loads(JUDGE_CONFIG.read_text())["features"]
CATEGORICAL: list[str] = ["city", "registered_via", "last_payment_method_id"]
NUMERIC: list[str] = [f for f in FEATURES if f not in CATEGORICAL]

# Manual-segment split of W1 (row indices into the stacked train_feb + test export).
SPLIT_PATH = W1_ROOT / "artifacts" / "sherlock_w1_manual" / "split_indices.npz"

# W1 tabular export: the current one if present, else the 2026-10-16 backup
# (which lacks the 4 trend features; they are derived exactly as in
# w1/src/data_processing/user_logs/monthly.py::_add_trend_features).
EXPORT_CANDIDATES = (
    W1_ROOT / "export-tabular-v5",
    WORKSHOPS / "data" / "_backup_20261114_165908" / "w1_export-tabular-v5",
)

OUT_DIR = WFINAL_ROOT / "deep_models" / "artifacts" / "customer_vae"
FIG_DIR = OUT_DIR / "figures"
CHECKPOINT = OUT_DIR / "customer_vae.pt"

SEED = 110
SEEDS = (110, 111, 112)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Architecture and training: W4 values (w4/src/autoencoder/autoencoder_vae.py).
HIDDEN_DIMS = (64, 32)
LR = 1e-3
BATCH_SIZE = 512
MAX_EPOCHS = 50
PATIENCE = 5
KL_ANNEAL_EPOCHS = 10
LOGVAR_CLAMP = (-10.0, 10.0)
ACTIVE_UNIT_THRESHOLD = 0.01

# Sweep: W4 explored beta in {0.5, 1, 4} and z in {8, 16, 32}.
BETAS = (0.5, 1.0, 2.0, 4.0)
Z_DIMS = (8, 16)
AE_Z_DIM = 16                       # deterministic AE of the same size, for comparison

# Segments: KMeans on mu, k chosen by silhouette with a minimum segment share.
K_RANGE = tuple(range(3, 9))
MIN_SEGMENT_SHARE = 0.05
SILHOUETTE_SAMPLE = 20_000
