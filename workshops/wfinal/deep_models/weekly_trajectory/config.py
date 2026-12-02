"""Paths, window layout, search space and defaults of the weekly trajectory model.

Search space, budget and protocol are the values of ``trajectory_models/config.py``.
"""

from pathlib import Path

import torch

# Inputs come from the W2 workshop (read only); outputs stay inside wfinal.
WFINAL_ROOT = Path(__file__).resolve().parents[2]
W2_ROOT = WFINAL_ROOT.parent / "w2"
EXPORT = W2_ROOT / "export-sequential-v6-manual"
FEATURE_DIR = W2_ROOT / "artifacts" / "sherlock_w2_v6_manual" / "feature_preparation"
DAILY_CKPT = W2_ROOT / "artifacts" / "sherlock_w2_v6_manual_traj" / "lstm" / "checkpoints" / "lstm_traj.pt"
DAILY_METRICS = W2_ROOT / "artifacts" / "sherlock_w2_v6_manual_traj" / "comparison" / "listening.csv"
OUT_DIR = WFINAL_ROOT / "deep_models" / "artifacts" / "weekly_trajectory"
OPTUNA_DIR = OUT_DIR / "optuna"
FIG_DIR = OUT_DIR / "figures"
# Fixed name: the selected variant is stored here and read by the environment.
CHECKPOINT = OUT_DIR / "weekly_lstm.pt"

SEED = 110
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Window layout: days 6..89 of the 90-day export = 12 weeks aligned to the cutoff.
N_WEEKS = 12
DROP_DAYS = 6
INPUT_WEEKS = 8
TARGET_WEEKS = tuple(range(INPUT_WEEKS, N_WEEKS))   # 8, 9, 10, 11 (0-indexed)
LAST_WEEK = N_WEEKS - 1                             # days 83..89

# Channels of the v6 export, in tensor order.
CH = ("num_25", "num_50", "num_75", "num_985", "num_100", "num_unq", "total_secs", "active",
      "tx_count", "tx_paid_sum", "tx_plan_days_sum",
      "tx_state_known", "tx_days_since_last", "tx_days_to_expire")
I = {c: i for i, c in enumerate(CH)}
LISTEN = CH[:7]
SONGS = ("num_25", "num_50", "num_75", "num_985", "num_100")
TARGETS = ("active_days", "log_secs", "log_songs")

# Architecture: "w2" = LSTM -> BatchNorm -> Linear (as the W2 models);
# "mlp" = LSTM(dropout 0.1) -> Linear-ReLU-Linear (first experiment, kept for the ablation).
HEAD = "w2"

# Optuna (same as trajectory_models/config.py).
N_TRIALS = 10
EPOCHS = 40
PATIENCE = 5
BATCH_SIZE = 512
HIDDEN_DIMS = (64, 128, 256)
LAYER_DIM_RANGE = (2, 3)
LR_RANGE = (1e-4, 1e-2)
WEIGHT_DECAY_RANGE = (1e-6, 1e-2)
GRAD_CLIP_NORM = 1.0

# Pipeline: rolling origins, then fine-tune on the last origin with lr x 0.3.
FINETUNE_LR_FACTOR = 0.3

# Configuration of the first (untuned) experiment; also used by the head ablation.
DEFAULT_PARAMS = {"hidden_dim": 64, "layer_dim": 2, "lr": 1e-3, "weight_decay": 0.0,
                  "batch_size": 1024, "head": HEAD}

VARIANTS = ("weekly LSTM: rolling + fine-tune", "weekly LSTM: rolling", "weekly LSTM: last-origin only")
