"""Next-week trajectory of a raw customer dict (W2 weekly trajectory LSTM).

The model and its weekly features live in ``wfinal/deep_models/weekly_trajectory``
(notebook ``wfinal/notebooks/w2_weekly_trajectory.ipynb``). It reads the last
8 weeks before the cutoff and predicts the following week. The trajectory given
to the agents has a level and a direction:

    exp_active_days    level: expected active days next week (0..7)
    exp_log_secs       level: log1p of expected listening seconds next week
    exp_log_songs      level: log1p of expected songs played next week
    delta_active_days  direction: exp_active_days - active days of the last observed week
    delta_log_secs     direction: exp_log_secs - log1p seconds of the last observed week

``trajectory_group`` names the shape (dormant / falling / stable / rising); it
is only used to analyse the policies, never as an input or a reward.

Payment is not forecast (the cohort is selected on its last transaction).

This module only turns a ``CustomerSelector`` dict into the 90-day v6 tensor
used to train the model (2016-11-03 .. 2017-01-31 for the env cutoff): one row
per day with log1p listening counters, an ``active`` flag on days with a log
row, and the transaction channels of ``SequenceBuilder``.
``check_trajectory_inputs.py`` verifies it against the W2 export.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .sequence_builder import SequenceBuilder, _CH as _V5_CH

WFINAL_ROOT = Path(__file__).resolve().parents[2]
if str(WFINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(WFINAL_ROOT))

from deep_models.weekly_trajectory.config import CH as _V6_CHANNELS, CHECKPOINT as DEFAULT_CHECKPOINT  # noqa: E402
from deep_models.weekly_trajectory.data import weekly  # noqa: E402
from deep_models.weekly_trajectory.model import WeeklyLSTM  # noqa: E402

FORECAST_NAMES: tuple[str, ...] = ("exp_active_days", "exp_log_secs", "exp_log_songs")
DIRECTION_NAMES: tuple[str, ...] = ("delta_active_days", "delta_log_secs")
TRAJECTORY_NAMES: tuple[str, ...] = FORECAST_NAMES + DIRECTION_NAMES

# Shapes of the trajectory (analysis only). Checked in this order.
DORMANT_MAX_DAYS = 1.0     # expected active days below this -> dormant
DIRECTION_MIN_DAYS = 1.0   # |delta_active_days| at least this -> falling / rising
TRAJECTORY_GROUPS: tuple[str, ...] = ("dormant", "falling", "stable", "rising")

_SEQ_DAYS = 90
_LOG_COLS = ("num_25", "num_50", "num_75", "num_985", "num_100", "num_unq", "total_secs")
_I = {c: i for i, c in enumerate(_V6_CHANNELS)}
# Positions inside the 14 weekly features (see deep_models/weekly_trajectory/data.py).
_W_ACTIVE_DAYS = 0
_W_LOG_SECS = 1 + _LOG_COLS.index("total_secs")


def weekly_features(raw: np.ndarray) -> np.ndarray:
    """(N, 90, 14) raw v6 days -> (N, 12, 14) weekly features (the model's input)."""
    return weekly(raw)[0]


def trajectory_group(trajectory) -> str:
    """Shape of one trajectory vector (TRAJECTORY_NAMES order)."""
    if trajectory[0] < DORMANT_MAX_DAYS:
        return "dormant"
    if trajectory[3] <= -DIRECTION_MIN_DAYS:
        return "falling"
    if trajectory[3] >= DIRECTION_MIN_DAYS:
        return "rising"
    return "stable"


class TrajectoryForecaster:
    """Forecast next-week behaviour for a raw customer dict (CustomerSelector format).

    Runs on CPU: one customer at a time inside the env, or the whole pool in a batch.
    """

    def __init__(self, checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
                 cutoff: str = "2017-01-31") -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Weekly trajectory checkpoint not found: {checkpoint_path}. Run "
                "wfinal/notebooks/w2_weekly_trajectory.ipynb (or, from workshops/wfinal, "
                "python -m deep_models.weekly_trajectory)."
            )
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.arch = ckpt["arch"]
        self._net = WeeklyLSTM(hidden=int(self.arch["hidden_dim"]),
                               layers=int(self.arch["layer_dim"]), head=self.arch["head"])
        self._net.load_state_dict(ckpt["state_dict"])
        self._net.eval()
        sc = ckpt["scaler"]
        self._xm, self._xs = np.asarray(sc["xm"]), np.asarray(sc["xs"])
        self._ym, self._ys = np.asarray(sc["ym"]), np.asarray(sc["ys"])
        self._input_weeks = int(ckpt["input_weeks"])
        self.variant = ckpt.get("variant")
        self._tx_builder = SequenceBuilder(cutoff=cutoff, n_days=_SEQ_DAYS)
        self._window_start = self._tx_builder.window_start

    # ------------------------------------------------------------------

    def build_sequence(self, customer: dict) -> np.ndarray:
        """Return the (90, 14) raw v6 day tensor for one customer."""
        seq = np.zeros((_SEQ_DAYS, len(_V6_CHANNELS)), dtype=np.float32)

        # Listening: one row per calendar day (duplicate rows summed), log1p, active flag.
        days: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(len(_LOG_COLS)))
        for log in customer.get("user_logs") or []:
            d = (pd.Timestamp(str(int(log["date"]))) - self._window_start).days
            if 0 <= d < _SEQ_DAYS:
                days[d] += [max(0.0, float(log.get(c, 0) or 0)) for c in _LOG_COLS]
        for d, values in days.items():
            seq[d, :len(_LOG_COLS)] = np.log1p(values)
            seq[d, _I["active"]] = 1.0

        # Transactions: reuse the v5 builder and keep the v6 channels.
        v5 = self._tx_builder.build({"transactions": customer.get("transactions") or []})[0]
        for name in ("tx_count", "tx_paid_sum", "tx_plan_days_sum",
                     "tx_state_known", "tx_days_since_last", "tx_days_to_expire"):
            seq[:, _I[name]] = v5[:, _V5_CH[name]]
        return seq

    def forecast_from_sequences(self, raw: np.ndarray) -> np.ndarray:
        """(N, 90, 14) raw sequences -> (N, 5) trajectories (TRAJECTORY_NAMES) for the week after the window."""
        feats = weekly_features(raw)[:, -self._input_weeks:, :]
        x = torch.from_numpy(((feats - self._xm) / self._xs).astype(np.float32))
        with torch.no_grad():
            out = self._net(x).numpy()
        active = 7.0 / (1.0 + np.exp(-out[:, 0]))
        amounts = np.maximum(out[:, 1:] * self._ys + self._ym, 0.0)
        last_week = feats[:, -1, :]
        direction = np.column_stack([
            active - last_week[:, _W_ACTIVE_DAYS],
            amounts[:, 0] - last_week[:, _W_LOG_SECS],
        ])
        return np.column_stack([active, amounts, direction]).astype(np.float32)

    def forecast(self, customer: dict) -> np.ndarray:
        """Return the 5-value trajectory (TRAJECTORY_NAMES) for one customer."""
        return self.forecast_from_sequences(self.build_sequence(customer)[None])[0]
